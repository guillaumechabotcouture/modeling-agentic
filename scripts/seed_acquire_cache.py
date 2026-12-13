#!/usr/bin/env python3
"""Seed AcquireCache from verified raw HTTP downloads in historical data_collected/manifest.json files."""
from __future__ import annotations

import argparse
import hashlib
import json
import mimetypes
import os
import re
import sys
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from v3.lib.acquire_cache import (  # noqa: E402
    AcquireCache,
    _parse_iso_timestamp,
    _read_regular_bytes,
    make_cache_key,
)

DEFAULT_SEED_ROOT = Path.home() / "modeling-agentic-keep" / "coiled_dmb"
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_EXCLUDED_DIR_NAMES = frozenset({
    "sealed_vault",
    "data_preholdout_stripped",
    "checkpoints",
    "state",
    ".git",
    "__pycache__",
    "tmp",
    ".tmp",
    "node_modules",
})
_PRIVATE_ROOT_NAMES = frozenset({
    "sealed_vault",
    "data_preholdout_stripped",
    "checkpoints",
    "state",
})
_DERIVED_MARKERS = (
    "derived",
    "extracted",
    "extraction",
    "parsed",
    "digitized",
    "compiled",
    "curated",
    "js-rendered",
    "filtered primary",
    "post query",
    "merged",
    "tidy",
    "summary",
    "cleaned",
    "processed",
    "table extraction",
    "html table",
    "pdf table",
    "full-text table extraction",
)
_POST_ONLY_URL_PATTERNS = (
    "qtoutputdata",
    "/atlasservice/rest/post/",
    "api.scb.se/ov0104/",
)
_BARE_ROOT_REJECT_EXTS = frozenset({".csv", ".tsv", ".json", ".txt"})
_HTML_URL_REJECT_EXTS = frozenset({".csv", ".tsv", ".txt"})


@dataclass
class _SeedCandidate:
    key: str
    url: str
    data: bytes
    sha256: str
    source: str
    retrieved_at: str
    content_type: str
    parsed_epoch: float | None
    rank: tuple[int, float]


def is_derived_entry(entry: Mapping[str, Any]) -> bool:
    """Return True if manifest metadata indicates a derived/extracted/transformed or non-GET artifact."""
    if entry.get("raw_http") is False:
        return True
    if entry.get("derived_from"):
        return True
    http_method = str(entry.get("http_method") or "").strip().upper()
    if http_method and http_method != "GET":
        return True
    blob = f"{entry.get('source') or ''}\n{entry.get('description') or ''}\n{entry.get('notes') or ''}".lower()
    return any(tok in blob for tok in _DERIVED_MARKERS)


def is_sealed_entry(entry: Mapping[str, Any]) -> bool:
    """Return True if the file on disk was stripped/sealed for pre-holdout protection."""
    return bool(entry.get("preholdout_sealed") or entry.get("raw_sha256"))


def _is_http_url(url: str) -> bool:
    parts = urlsplit(url)
    return parts.scheme.lower() in ("http", "https") and bool(parts.netloc)


def _looks_like_html_or_xml(data: bytes) -> bool:
    raw = data[3:] if data.startswith(b"\xef\xbb\xbf") else data
    head = raw.lstrip()[:1024].lower()
    if not head:
        return False
    if head.startswith((
        b"<!doctype",
        b"<html",
        b"<?xml",
        b"<head",
        b"<body",
        b"<article",
        b"<section",
        b"<div",
        b"<table",
        b"<!--",
    )):
        return True
    return b"<html" in head or b"<!doctype html" in head or b"<?xml" in head


def _has_synthesized_json_wrappers(data: bytes, ext: str) -> bool:
    raw = data[3:] if data.startswith(b"\xef\xbb\xbf") else data
    stripped = raw.lstrip()
    if ext != ".json" and not stripped.startswith(b"{"):
        return False
    try:
        doc = json.loads(stripped.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        return False
    if not isinstance(doc, dict):
        return False
    if "PagesFetched" in doc or "pages_fetched" in doc:
        return True
    return {"query", "n_kept", "results"}.issubset(doc.keys())


def validate_raw_payload(
    url: str,
    filename: str,
    data: bytes,
    entry: Mapping[str, Any] | None = None,
) -> tuple[bool, str]:
    """Validate content magic, URL/filename consistency, and non-POST/non-wrapper provenance."""
    parts = urlsplit(url)
    url_low = url.lower()
    url_path_low = parts.path.lower()
    ext = Path(filename).suffix.lower()
    explicit_method = str((entry or {}).get("http_method") or "").strip().upper()

    if any(pat in url_low for pat in _POST_ONLY_URL_PATTERNS) and explicit_method != "GET":
        return False, "skipped_derived"

    if parts.path in ("", "/") and not parts.query and ext in _BARE_ROOT_REJECT_EXTS:
        return False, "skipped_derived"

    if url_path_low.endswith((".gz", ".gzip")) and not data.startswith(b"\x1f\x8b"):
        return False, "skipped_mismatch"

    if url_path_low.endswith((".zip", ".xlsx", ".docx")) and not data.startswith((b"PK\x03\x04", b"PK\x05\x06")):
        return False, "skipped_mismatch"

    if url_path_low.endswith(".pdf") and not data.lstrip().startswith(b"%PDF-"):
        return False, "skipped_mismatch"

    if url_path_low.endswith((".html", ".htm", ".aspx", ".php")) or "/article/" in url_path_low:
        if ext in _HTML_URL_REJECT_EXTS or not _looks_like_html_or_xml(data):
            return False, "skipped_mismatch"

    if _has_synthesized_json_wrappers(data, ext):
        return False, "skipped_derived"

    return True, ""


def _is_sealed_run_manifest(manifest_path: Path) -> bool:
    """Return True if sibling output/holdout_seal_audit.json reports an active holdout seal (fail closed)."""
    audit_path = manifest_path.parent.parent / "output" / "holdout_seal_audit.json"
    if not audit_path.exists() and not audit_path.is_symlink():
        return False
    raw = _read_regular_bytes(audit_path)
    if raw is None:
        return True
    try:
        doc = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        return True
    if not isinstance(doc, dict):
        return True
    if doc.get("currently_sealed") is True:
        return True
    return str(doc.get("seal_status") or "").strip().lower() == "sealed"


def _safe_resolve_data_file(data_dir: Path, raw_filename: str) -> Path | None:
    if not raw_filename or raw_filename.strip() != raw_filename:
        return None
    rel = Path(raw_filename)
    if rel.is_absolute() or ".." in rel.parts or not rel.parts:
        return None
    if len(rel.parts) > 1 and rel.parts[0] == "data_collected" and not (data_dir / rel).exists():
        rel = Path(*rel.parts[1:])
    cur = data_dir
    for part in rel.parts:
        cur = cur / part
        if cur.is_symlink():
            return None
    return cur


def iter_manifest_entries(manifest_path: Path) -> list[dict[str, Any]]:
    """Parse list/dict manifest.json safely and deduplicate mirrored files/datasets lists."""
    raw = _read_regular_bytes(manifest_path)
    if raw is None:
        return []
    try:
        doc = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        return []
    items: list[dict[str, Any]] = []
    if isinstance(doc, list):
        items = [x for x in doc if isinstance(x, dict)]
    elif isinstance(doc, dict):
        for key in ("files", "datasets"):
            val = doc.get(key)
            if isinstance(val, list):
                items.extend(x for x in val if isinstance(x, dict))
            elif isinstance(val, dict):
                for ek, ev in val.items():
                    if isinstance(ev, dict):
                        rec = dict(ev)
                        rec.setdefault("filename", str(ek))
                        items.append(rec)
    seen: set[str] = set()
    deduped: list[dict[str, Any]] = []
    for it in items:
        sig = json.dumps(it, sort_keys=True, ensure_ascii=False)
        if sig not in seen:
            seen.add(sig)
            deduped.append(it)
    return deduped


def find_manifests(roots: Sequence[str | Path]) -> list[Path]:
    """Walk roots without following symlinks and return unsealed data_collected/manifest.json paths."""
    found: list[Path] = []
    seen_real: set[Path] = set()
    for raw_root in roots:
        root = Path(raw_root).expanduser()
        if not root.exists() or root.is_symlink() or not root.is_dir():
            continue
        if root.name in _PRIVATE_ROOT_NAMES:
            continue
        for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
            dp = Path(dirpath)
            dirnames[:] = sorted(
                d for d in dirnames
                if d not in _EXCLUDED_DIR_NAMES and not (dp / d).is_symlink()
            )
            if dp.name == "data_collected" and "manifest.json" in filenames:
                mp = dp / "manifest.json"
                if mp.is_symlink():
                    continue
                try:
                    rel_parts = mp.relative_to(root).parts
                except ValueError:
                    continue
                if any(part in _EXCLUDED_DIR_NAMES for part in rel_parts):
                    continue
                if _is_sealed_run_manifest(mp):
                    continue
                real_mp = mp.resolve()
                if real_mp not in seen_real:
                    seen_real.add(real_mp)
                    found.append(mp)
    return found


def seed_from_roots(
    roots: Sequence[str | Path],
    *,
    cache_dir: str | Path | None = None,
    exclude_regex: str | None = None,
    dry_run: bool = False,
) -> dict[str, int]:
    """Scan unsealed manifests under roots and seed newest verified raw HTTP payloads into AcquireCache."""
    exclude_re = re.compile(exclude_regex, re.I) if exclude_regex else None
    cache = None if dry_run else AcquireCache(cache_dir=cache_dir, mode="readwrite")
    now_ep = time.time()
    counts: dict[str, int] = {
        "scanned": 0,
        "seeded": 0,
        "skipped_derived": 0,
        "skipped_sealed": 0,
        "skipped_mismatch": 0,
        "skipped_excluded": 0,
        "skipped_non_http": 0,
        "skipped_conflict": 0,
        "skipped_older": 0,
        "failed_writes": 0,
        "bytes_seeded": 0,
    }
    best_by_key: dict[str, _SeedCandidate] = {}

    for manifest_path in find_manifests(roots):
        data_dir = manifest_path.parent
        manifest_by_key: dict[str, list[_SeedCandidate]] = {}

        for entry in iter_manifest_entries(manifest_path):
            counts["scanned"] += 1
            filename = str(entry.get("filename") or entry.get("path") or entry.get("file") or "").strip()
            source_url = str(entry.get("source_url") or "").strip()
            alt_url = str(entry.get("url") or "").strip()
            url = source_url or alt_url
            source = str(entry.get("source") or "").strip()
            description = str(entry.get("description") or "").strip()

            if exclude_re and any(
                exclude_re.search(val) for val in (filename, source_url, alt_url, source, description) if val
            ):
                counts["skipped_excluded"] += 1
                continue
            if is_sealed_entry(entry):
                counts["skipped_sealed"] += 1
                continue
            if is_derived_entry(entry):
                counts["skipped_derived"] += 1
                continue
            if not _is_http_url(url):
                counts["skipped_non_http"] += 1
                continue

            expected_sha = str(entry.get("sha256") or "").strip().lower()
            fp = _safe_resolve_data_file(data_dir, filename)
            data = _read_regular_bytes(fp) if fp is not None else None
            if not data or not _SHA256_RE.match(expected_sha) or hashlib.sha256(data).hexdigest() != expected_sha:
                counts["skipped_mismatch"] += 1
                continue

            payload_ok, fail_bucket = validate_raw_payload(url, filename, data, entry)
            if not payload_ok:
                counts[fail_bucket] += 1
                continue

            retrieved_at = str(entry.get("retrieved_at") or "").strip()
            parsed_ep: float | None = None
            if retrieved_at:
                parsed = _parse_iso_timestamp(retrieved_at, now=now_ep)
                if parsed is None:
                    counts["skipped_mismatch"] += 1
                    continue
                parsed_ep = parsed[0]
                rank = (1, parsed_ep)
            else:
                try:
                    mtime = min(float(fp.stat().st_mtime), now_ep) if fp is not None else 0.0
                except OSError:
                    mtime = 0.0
                rank = (0, mtime)

            ctype = str(entry.get("content_type") or "") or (mimetypes.guess_type(filename)[0] or "")
            key = make_cache_key("GET", url)
            manifest_by_key.setdefault(key, []).append(
                _SeedCandidate(
                    key=key,
                    url=url,
                    data=data,
                    sha256=expected_sha,
                    source=source,
                    retrieved_at=retrieved_at,
                    content_type=ctype,
                    parsed_epoch=parsed_ep,
                    rank=rank,
                )
            )

        for key, cands in manifest_by_key.items():
            if len({c.sha256 for c in cands}) > 1:
                counts["skipped_conflict"] += len(cands)
                continue
            cands.sort(key=lambda c: c.rank, reverse=True)
            winner = cands[0]
            if len(cands) > 1:
                counts["skipped_older"] += len(cands) - 1
            prev = best_by_key.get(key)
            if prev is None:
                best_by_key[key] = winner
            elif winner.rank > prev.rank:
                best_by_key[key] = winner
                counts["skipped_older"] += 1
            else:
                counts["skipped_older"] += 1

    for key, cand in best_by_key.items():
        if cache is None:
            counts["seeded"] += 1
            counts["bytes_seeded"] += len(cand.data)
            continue
        if cand.parsed_epoch is not None and cache.has_newer_entry(key, cand.parsed_epoch):
            counts["skipped_older"] += 1
            continue
        seeded_key = cache.seed_entry(
            cand.url,
            cand.data,
            source=cand.source,
            retrieved_at=cand.retrieved_at,
            content_type=cand.content_type,
            preserve_newer=True,
        )
        if seeded_key:
            counts["seeded"] += 1
            counts["bytes_seeded"] += len(cand.data)
        else:
            counts["failed_writes"] += 1

    return counts


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Seed AcquireCache from verified raw downloads in manifest.json files.")
    parser.add_argument("--roots", nargs="+", default=[str(DEFAULT_SEED_ROOT)], help="Root directories to scan.")
    parser.add_argument("--cache-dir", default=None, help="Target AcquireCache directory.")
    parser.add_argument("--exclude-regex", default=None, help="Case-insensitive regex to exclude matching entries.")
    parser.add_argument("--dry-run", action="store_true", help="Verify and report counts without writing to cache.")
    args = parser.parse_args(argv)
    summary = seed_from_roots(
        args.roots, cache_dir=args.cache_dir, exclude_regex=args.exclude_regex, dry_run=args.dry_run
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
