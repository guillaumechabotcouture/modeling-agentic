"""Comprehensive unit tests for v3/lib/acquire_cache.py and scripts/seed_acquire_cache.py."""
from __future__ import annotations

import ast
import gzip
import hashlib
import json
import os
import re
import subprocess
import sys
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

from scripts import seed_acquire_cache
from v3.lib.acquire_cache import (
    AcquireCache,
    DEFAULT_CACHE_DIR,
    _redact_headers,
    _redact_url,
    get_default_cache,
    make_cache_key,
    validate_cache_dir,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _recent_iso(hours_ago: float = 1.0) -> str:
    return (datetime.now(timezone.utc) - timedelta(hours=hours_ago)).strftime("%Y-%m-%dT%H:%M:%SZ")


class _FakeBlobClient:
    def __init__(self, store: dict[tuple[str, str], bytes], key: tuple[str, str], fail: bool = False) -> None:
        self._store = store
        self._key = key
        self._fail = fail

    def upload_blob(self, payload: bytes, overwrite: bool = True, timeout: int | None = None) -> None:
        if self._fail:
            raise RuntimeError("simulated blob upload failure")
        self._store[self._key] = bytes(payload)

    def download_blob(self, timeout: int | None = None) -> Any:
        if self._fail:
            raise RuntimeError("simulated blob download failure")
        if self._key not in self._store:
            raise KeyError(self._key)
        raw = self._store[self._key]
        return type("_DL", (), {"readall": lambda _self: raw})()


class _FakeBlobService:
    def __init__(self, fail: bool = False) -> None:
        self.store: dict[tuple[str, str], bytes] = {}
        self.fail = fail

    def get_blob_client(self, container: str, name: str) -> _FakeBlobClient:
        return _FakeBlobClient(self.store, (container, name), fail=self.fail)


# ---------------------------------------------------------------------------
# 1. make_cache_key canonicalization & collision prevention
# ---------------------------------------------------------------------------


def test_make_cache_key_determinism_and_query_invariance() -> None:
    k1 = make_cache_key("get", "HTTPS://API.Example.ORG/v1/series?z=9&a=1#frag1")
    k2 = make_cache_key("GET", "https://api.example.org/v1/series?a=1&z=9#frag2")
    k3 = make_cache_key("GET", "https://api.example.org/v1/series", params={"z": 9, "a": 1, "ignored": None})
    k4 = make_cache_key("GET", "https://api.example.org/v1/series?z=9", params={"a": "1"})

    assert len(k1) == 64 and re.fullmatch(r"[0-9a-f]{64}", k1)
    assert k1 == k2 == k3 == k4

    # Method, path case, and body differences must change key
    assert make_cache_key("POST", "https://api.example.org/v1/series?a=1&z=9") != k1
    assert make_cache_key("GET", "https://api.example.org/v1/Series?a=1&z=9") != k1

    # Mapping body key order invariance & str/bytes equivalence
    kb1 = make_cache_key("POST", "https://api.example.org/q", body={"b": 2, "a": [1, 3]})
    kb2 = make_cache_key("POST", "https://api.example.org/q", body={"a": [1, 3], "b": 2})
    kb3 = make_cache_key("POST", "https://api.example.org/q", body={"a": [1, 2], "b": 2})
    assert kb1 == kb2
    assert kb1 != kb3
    assert make_cache_key("POST", "https://api.example.org/q", body="hello") == make_cache_key(
        "POST", "https://api.example.org/q", body=b"hello"
    )


def test_make_cache_key_body_kind_accept_and_wayback_scope_separation() -> None:
    # Default empty optional axes preserve the exact legacy GET digest
    url = "https://api.example.org/v1/series?a=1"
    legacy = hashlib.sha256(
        json.dumps(["GET", url], separators=(",", ":"), ensure_ascii=False).encode("utf-8") + b"\x00"
    ).hexdigest()
    assert make_cache_key("GET", url) == legacy
    assert make_cache_key("GET", url, body_kind="", accept="", cache_scope="") == legacy

    # POST JSON vs POST form with identical body dict must NEVER collide
    k_json = make_cache_key("POST", "https://api.example.org/q", body={"a": 1}, body_kind="json")
    k_form = make_cache_key("POST", "https://api.example.org/q", body={"a": 1}, body_kind="form")
    k_raw = make_cache_key("POST", "https://api.example.org/q", body={"a": 1})
    assert len({k_json, k_form, k_raw}) == 3

    # Accept header variants must NEVER collide
    k_acc_json = make_cache_key("GET", url, accept="application/json")
    k_acc_csv = make_cache_key("GET", url, accept="text/csv")
    assert len({legacy, k_acc_json, k_acc_csv}) == 3

    # Wayback archive scopes must NEVER collide with live GET or different cutoffs
    k_wb_2023 = make_cache_key("GET", url, cache_scope="wayback:20231231")
    k_wb_2024 = make_cache_key("GET", url, cache_scope="wayback:20241231")
    assert len({legacy, k_wb_2023, k_wb_2024}) == 3
    # Case-insensitive normalization on body_kind / accept / cache_scope
    assert make_cache_key("GET", url, accept="Text/CSV", cache_scope="Wayback:2024") == make_cache_key(
        "GET", url, accept="text/csv", cache_scope="wayback:2024"
    )


# ---------------------------------------------------------------------------
# 2. Local L1 cache: roundtrip, atomicity, corruption, symlink, TTL, modes
# ---------------------------------------------------------------------------


def test_readwrite_roundtrip_layout_and_stats(tmp_path: Path) -> None:
    cache = AcquireCache(tmp_path, mode="readwrite")
    url = "https://data.example.test/api/v1/table?b=2&a=1"
    key = make_cache_key("GET", url)
    payload = b"col1,col2\n2018,12.5\n"

    assert cache.get(key) is None
    assert cache.put(
        key,
        payload,
        meta={
            "url": url,
            "final_url": url,
            "status_code": 200,
            "content_type": "text/csv",
            "headers": {"ETag": '"abc"'},
            "from_wayback": False,
        },
    )

    shard = tmp_path / key[:2]
    assert (shard / f"{key}.bin").is_file()
    assert (shard / f"{key}.meta.json").is_file()
    assert not list(shard.glob("*.tmp"))

    hit = cache.get(key)
    assert hit is not None
    got_data, got_meta = hit
    assert got_data == payload
    assert got_meta["sha256"] == _sha256(payload)
    assert got_meta["bytes"] == len(payload)
    assert got_meta["status_code"] == 200
    assert got_meta["url"] == url
    assert got_meta["final_url"] == url
    assert got_meta["content_type"] == "text/csv"
    assert got_meta["headers"] == {"ETag": '"abc"'}
    assert got_meta["from_wayback"] is False
    assert isinstance(got_meta["cached_at_epoch"], float)
    assert isinstance(got_meta["cached_at_utc"], str) and got_meta["cached_at_utc"]

    st = cache.stats()
    assert st == {
        "hits": 1,
        "misses": 1,
        "writes": 1,
        "blob_hits": 0,
        "mode": "readwrite",
        "cache_dir": str(tmp_path),
    }


def test_seal_lock_overrides_explicit_modes_and_blocks_live_instances(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cache_dir = tmp_path / "cache"
    seed_cache = AcquireCache(cache_dir, mode="readwrite")
    key = make_cache_key("GET", "https://data.example.test/sealed")
    assert seed_cache.put(key, b"payload", meta={"url": "https://data.example.test/sealed"})

    for env_var in ("V3_SEAL_ACTIVE", "MA_ACQUIRE_CACHE_LOCKED"):
        monkeypatch.delenv("V3_SEAL_ACTIVE", raising=False)
        monkeypatch.delenv("MA_ACQUIRE_CACHE_LOCKED", raising=False)
        monkeypatch.setenv(env_var, "1")

        # Even explicit readwrite/readonly + blob_account MUST be forced off
        c_rw = AcquireCache(cache_dir, mode="readwrite", blob_account="validacct123")
        c_ro = AcquireCache(cache_dir, mode="readonly", blob_account="validacct123")
        assert c_rw.mode == "off" and c_rw.blob_account == ""
        assert c_ro.mode == "off" and c_ro.blob_account == ""
        assert c_rw.get(key) is None
        assert c_ro.get(key) is None
        assert c_rw.put(key, b"new", meta={"url": "https://data.example.test/sealed"}) is False

        # Existing pre-constructed cache handle MUST ALSO refuse get/put once locked
        assert seed_cache.get(key) is None
        assert seed_cache.put(key, b"new2", meta={"url": "https://data.example.test/sealed"}) is False

        # get_default_cache() must also resolve to off
        monkeypatch.setenv("MA_ACQUIRE_CACHE", "readwrite")
        monkeypatch.setenv("MA_ACQUIRE_CACHE_DIR", str(cache_dir))
        assert get_default_cache().mode == "off"


def test_blank_config_safety_and_workspace_forbidden_rejection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("V3_SEAL_ACTIVE", raising=False)
    monkeypatch.delenv("MA_ACQUIRE_CACHE_LOCKED", raising=False)
    monkeypatch.delenv("MA_ACQUIRE_FORBIDDEN_DIRS", raising=False)

    # Blank MA_ACQUIRE_CACHE defaults to readwrite; blank cache_dir defaults to DEFAULT_CACHE_DIR (never CWD!)
    monkeypatch.setenv("MA_ACQUIRE_CACHE", "   ")
    monkeypatch.setenv("MA_ACQUIRE_CACHE_DIR", "   ")
    c_blank = AcquireCache()
    assert c_blank.mode == "readwrite"
    assert c_blank.cache_dir == DEFAULT_CACHE_DIR
    assert c_blank.cache_dir != Path(".")

    c_blank_arg = AcquireCache(cache_dir="  ", mode="  ")
    assert c_blank_arg.mode == "readwrite"
    assert c_blank_arg.cache_dir == DEFAULT_CACHE_DIR

    # Workspace/log/state forbidden parents force mode="off"
    ws = tmp_path / "workspace"
    ws.mkdir()
    c_inside_kw = AcquireCache(ws / "sub_cache", mode="readwrite", forbidden_parents=[ws], blob_account="validacct123")
    assert c_inside_kw.mode == "off" and c_inside_kw.blob_account == ""
    c_eq_kw = AcquireCache(ws, mode="readwrite", forbidden_parents=[ws])
    assert c_eq_kw.mode == "off"

    monkeypatch.setenv("MA_ACQUIRE_FORBIDDEN_DIRS", os.pathsep.join([str(ws), str(tmp_path / "logs")]))
    c_inside_env = AcquireCache(ws / "nested" / "cache", mode="readwrite", blob_account="validacct123")
    assert c_inside_env.mode == "off" and c_inside_env.blob_account == ""

    # Symlink cache_dir checked BEFORE resolve() forces mode="off" and raises in validate_cache_dir()
    real_target = tmp_path / "real_cache"
    real_target.mkdir()
    sym_cache = tmp_path / "sym_cache"
    sym_cache.symlink_to(real_target)
    c_sym = AcquireCache(sym_cache, mode="readwrite", blob_account="validacct123")
    assert c_sym.mode == "off" and c_sym.blob_account == ""

    with pytest.raises(ValueError, match="symlink"):
        validate_cache_dir(sym_cache, forbidden_dirs=[ws])
    with pytest.raises(ValueError, match="protected"):
        validate_cache_dir(ws / "cache", forbidden_dirs=[ws])
    with pytest.raises(ValueError, match="protected"):
        validate_cache_dir(ws, forbidden_dirs=[ws])
    with pytest.raises(ValueError, match="empty"):
        validate_cache_dir("   ")
    assert validate_cache_dir(real_target, forbidden_dirs=[ws]) == real_target.resolve()


def test_sensitive_header_and_url_redaction_in_meta_json(tmp_path: Path) -> None:
    assert _redact_headers({
        "Authorization": "Bearer secret",
        "cookie": "sid=123",
        "Set-Cookie": "sid=456",
        "Proxy-Authorization": "Basic abc",
        "X-API-Key": "k1",
        "x-auth-token": "t1",
        "Content-Type": "application/json",
        "ETag": '"v1"',
    }) == {"Content-Type": "application/json", "ETag": '"v1"'}

    raw_url = (
        "https://user:pw@api.example.test/data"
        "?token=tok1&api_key=ak1&apikey=ak2&key=k1&access_token=at1"
        "&sig=s1&signature=s2&auth=a1&password=p1&secret=sec1&year=2020"
    )
    redacted = _redact_url(raw_url)
    for leaked in ("pw", "tok1", "ak1", "ak2", "k1", "at1", "s1", "s2", "a1", "p1", "sec1"):
        assert leaked not in redacted
    assert "year=2020" in redacted
    assert "REDACTED@api.example.test" in redacted

    cache = AcquireCache(tmp_path, mode="readwrite")
    key = make_cache_key("GET", raw_url)
    assert cache.put(
        key,
        b'{"ok":1}',
        meta={
            "url": raw_url,
            "final_url": raw_url,
            "status_code": 200,
            "headers": {"Authorization": "Bearer topsecret", "X-Api-Key": "k99", "ETag": '"e1"'},
        },
    )
    meta_on_disk = (tmp_path / key[:2] / f"{key}.meta.json").read_text(encoding="utf-8")
    for leaked in ("topsecret", "k99", "tok1", "ak1", "sec1", "user:pw"):
        assert leaked not in meta_on_disk
    parsed = json.loads(meta_on_disk)
    assert parsed["headers"] == {"ETag": '"e1"'}


def test_freshness_preserve_newer_and_write_failure_propagation(tmp_path: Path) -> None:
    cache = AcquireCache(tmp_path, mode="readwrite", default_ttl_s=30 * 86400)
    url = "https://api.example.test/series"

    # Historical retrieved_at preserves its true epoch instead of resetting TTL to now
    old_iso = "2024-05-01T00:00:00Z"
    k = cache.seed_entry(url, b"v_old", params={"b": 2, "a": 1}, retrieved_at=old_iso)
    assert k == make_cache_key("GET", url, params={"a": 1, "b": 2})
    # Default 30-day TTL must expire the 2024 entry!
    assert cache.get(k) is None
    # Large TTL retrieves it with exact historical epoch AND params appended in url/final_url
    hit_old = cache.get(k, ttl_s=10 * 365 * 86400)
    assert hit_old is not None
    assert hit_old[0] == b"v_old"
    assert abs(hit_old[1]["cached_at_epoch"] - datetime(2024, 5, 1, tzinfo=timezone.utc).timestamp()) < 1.0
    assert "a=1" in hit_old[1]["url"] and "b=2" in hit_old[1]["url"]
    assert "a=1" in hit_old[1]["final_url"] and "b=2" in hit_old[1]["final_url"]

    # Newer timestamp overwrites older entry
    newer_iso = _recent_iso(hours_ago=2)
    assert cache.seed_entry(url, b"v_new", params={"a": 1, "b": 2}, retrieved_at=newer_iso, preserve_newer=True) == k
    hit_new = cache.get(k)
    assert hit_new is not None and hit_new[0] == b"v_new"

    # Older timestamp with preserve_newer=True MUST NOT overwrite the newer entry
    older_iso = _recent_iso(hours_ago=24)
    assert cache.seed_entry(url, b"v_stale", params={"a": 1, "b": 2}, retrieved_at=older_iso, preserve_newer=True) == ""
    hit_after = cache.get(k)
    assert hit_after is not None and hit_after[0] == b"v_new"

    # Invalid and future retrieved_at timestamps are rejected gracefully
    assert cache.seed_entry("https://api.example.test/bad_ts", b"x", retrieved_at="not-a-timestamp") == ""
    future_iso = (datetime.now(timezone.utc) + timedelta(days=30)).strftime("%Y-%m-%dT%H:%M:%SZ")
    assert cache.seed_entry("https://api.example.test/future_ts", b"x", retrieved_at=future_iso) == ""

    # Readonly / write failure returns "" from seed_entry
    ro = AcquireCache(tmp_path, mode="readonly")
    assert ro.seed_entry("https://api.example.test/ro", b"x") == ""


def test_corruption_and_symlink_detection(tmp_path: Path) -> None:
    cache = AcquireCache(tmp_path, mode="readwrite")
    key = make_cache_key("GET", "https://data.example.test/file.bin")
    assert cache.put(key, b"original-bytes", meta={"url": "https://data.example.test/file.bin"})
    assert cache.get(key) is not None

    # Tamper .bin bytes -> sha256 mismatch must miss
    bin_path = tmp_path / key[:2] / f"{key}.bin"
    bin_path.write_bytes(b"tampered-bytes")
    assert cache.get(key) is None

    # Restore valid entry, then replace .bin with symlink -> must refuse/miss
    assert cache.put(key, b"original-bytes", meta={"url": "https://data.example.test/file.bin"})
    outside = tmp_path / "outside.bin"
    outside.write_bytes(b"original-bytes")
    bin_path.unlink()
    bin_path.symlink_to(outside)
    assert cache.get(key) is None
    assert cache.put(key, b"new-bytes", meta={"url": "https://data.example.test/file.bin"}) is False


def test_ttl_expiry_and_override(tmp_path: Path) -> None:
    cache = AcquireCache(tmp_path, mode="readwrite", default_ttl_s=3600)
    key = make_cache_key("GET", "https://data.example.test/ttl")
    old_ts = time.time() - 7200
    assert cache.put(key, b"stale-data", meta={"url": "https://data.example.test/ttl", "cached_at_epoch": old_ts})

    assert cache.get(key) is None
    hit = cache.get(key, ttl_s=10000)
    assert hit is not None and hit[0] == b"stale-data"
    assert cache.get(key, ttl_s=60) is None


def test_modes_readonly_off_and_invalid_defaults_to_off(tmp_path: Path) -> None:
    rw = AcquireCache(tmp_path, mode="readwrite")
    key = make_cache_key("GET", "https://data.example.test/modes")
    assert rw.put(key, b"cached-ok", meta={"url": "https://data.example.test/modes"})

    ro = AcquireCache(tmp_path, mode="readonly")
    assert ro.mode == "readonly"
    hit = ro.get(key)
    assert hit is not None and hit[0] == b"cached-ok"
    key2 = make_cache_key("GET", "https://data.example.test/new")
    assert ro.put(key2, b"must-not-write", meta={"url": "https://data.example.test/new"}) is False
    assert ro.stats()["writes"] == 0
    assert not (tmp_path / key2[:2] / f"{key2}.bin").exists()

    off = AcquireCache(tmp_path, mode="off")
    assert off.mode == "off"
    assert off.get(key) is None
    assert off.put(key2, b"must-not-write", meta={"url": "https://data.example.test/new"}) is False

    bad = AcquireCache(tmp_path, mode="unknown-mode")
    assert bad.mode == "off"
    assert bad.get(key) is None


def test_non_200_and_empty_bytes_never_cached(tmp_path: Path) -> None:
    cache = AcquireCache(tmp_path, mode="readwrite")
    for status in (403, 404, 500, 503, 302, None):
        k = make_cache_key("GET", f"https://data.example.test/status/{status}")
        assert cache.put(k, b"error body", meta={"url": "https://data.example.test", "status_code": status}) is False
        assert not (tmp_path / k[:2] / f"{k}.bin").exists()

    k_empty = make_cache_key("GET", "https://data.example.test/empty")
    assert cache.put(k_empty, b"", meta={"url": "https://data.example.test/empty", "status_code": 200}) is False
    assert not (tmp_path / k_empty[:2] / f"{k_empty}.bin").exists()
    assert cache.stats()["writes"] == 0


def test_seed_entry_and_get_default_cache_env_switching(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    dir_a = tmp_path / "cache_a"
    dir_b = tmp_path / "cache_b"

    monkeypatch.delenv("V3_SEAL_ACTIVE", raising=False)
    monkeypatch.delenv("MA_ACQUIRE_CACHE_LOCKED", raising=False)
    monkeypatch.delenv("MA_ACQUIRE_FORBIDDEN_DIRS", raising=False)
    monkeypatch.setenv("MA_ACQUIRE_CACHE", "readwrite")
    monkeypatch.setenv("MA_ACQUIRE_CACHE_DIR", str(dir_a))
    monkeypatch.delenv("MA_ACQUIRE_BLOB_ACCOUNT", raising=False)

    c1 = get_default_cache()
    c1_again = get_default_cache()
    assert c1 is c1_again
    assert c1.cache_dir == dir_a and c1.mode == "readwrite"

    k = c1.seed_entry(
        "https://api.example.test/items",
        b'{"ok":true}',
        params={"b": 2, "a": 1},
        source="Example REST API",
        retrieved_at=_recent_iso(hours_ago=2),
        content_type="application/json",
    )
    assert k == make_cache_key("GET", "https://api.example.test/items?a=1&b=2")
    got = c1.get(k)
    assert got is not None and got[0] == b'{"ok":true}' and got[1]["source"] == "Example REST API"
    assert "a=1" in got[1]["url"] and "b=2" in got[1]["final_url"]

    monkeypatch.setenv("MA_ACQUIRE_CACHE", "readonly")
    monkeypatch.setenv("MA_ACQUIRE_CACHE_DIR", str(dir_b))
    c2 = get_default_cache()
    assert c2 is not c1
    assert c2.mode == "readonly" and c2.cache_dir == dir_b
    assert DEFAULT_CACHE_DIR.name == "acquire"


def test_thread_safe_concurrent_puts_and_gets(tmp_path: Path) -> None:
    cache = AcquireCache(tmp_path, mode="readwrite")
    errors: list[Exception] = []

    def _worker(tid: int) -> None:
        try:
            for i in range(20):
                url = f"https://data.example.test/item/{i % 5}"
                key = make_cache_key("GET", url)
                body = f"payload-thread-{tid}-iter-{i}".encode("utf-8")
                cache.put(key, body, meta={"url": url, "status_code": 200})
                res = cache.get(key)
                if res is not None:
                    raw, meta = res
                    assert _sha256(raw) == meta["sha256"]
        except Exception as exc:  # pragma: no cover
            errors.append(exc)

    threads = [threading.Thread(target=_worker, args=(t,)) for t in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors


# ---------------------------------------------------------------------------
# 3. Optional Azure Blob L2 shared cache + cooldown + silent fail-open
# ---------------------------------------------------------------------------


def test_blob_account_validation_cooldown_and_l2_readwrite_vs_readonly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for bad_acct in ("UPPERCASE", "ab", "a" * 25, "bad-dash", "https://acct.blob.core.windows.net"):
        c = AcquireCache(tmp_path / "bad", blob_account=bad_acct)
        assert c.blob_account == ""

    fake_svc = _FakeBlobService()
    c_writer = AcquireCache(tmp_path / "l1_writer", mode="readwrite", blob_account="validacct123")
    c_writer._blob_svc = fake_svc
    key = make_cache_key("GET", "https://data.example.test/shared")
    assert c_writer.put(key, b"shared-payload", meta={"url": "https://data.example.test/shared"})
    assert ("outputs", f"acquire-cache/{key[:2]}/{key}.bin") in fake_svc.store
    assert ("outputs", f"acquire-cache/{key[:2]}/{key}.meta.json") in fake_svc.store

    # Reader in readonly mode hits L2 in memory without writing to L1 disk
    ro_dir = tmp_path / "l1_ro"
    c_ro = AcquireCache(ro_dir, mode="readonly", blob_account="validacct123")
    c_ro._blob_svc = fake_svc
    hit_ro = c_ro.get(key)
    assert hit_ro is not None and hit_ro[0] == b"shared-payload"
    assert c_ro.stats()["blob_hits"] == 1
    assert not (ro_dir / key[:2] / f"{key}.bin").exists()

    # Reader in readwrite mode hits L2 and populates L1 on disk
    rw_dir = tmp_path / "l1_rw"
    c_rw = AcquireCache(rw_dir, mode="readwrite", blob_account="validacct123")
    c_rw._blob_svc = fake_svc
    hit_rw = c_rw.get(key)
    assert hit_rw is not None and hit_rw[0] == b"shared-payload"
    assert c_rw.stats()["blob_hits"] == 1
    assert (rw_dir / key[:2] / f"{key}.bin").is_file()

    # Subsequent get hits L1 (blob_hits unchanged)
    c_rw._blob_svc = _FakeBlobService(fail=True)
    hit_l1 = c_rw.get(key)
    assert hit_l1 is not None and hit_l1[0] == b"shared-payload"
    assert c_rw.stats()["blob_hits"] == 1

    # Broken blob service must fail open silently
    c_broken = AcquireCache(tmp_path / "l1_broken", mode="readwrite", blob_account="validacct123")
    c_broken._blob_svc = _FakeBlobService(fail=True)
    assert c_broken.get(key) is None
    assert c_broken.put(key, b"local-still-works", meta={"url": "https://data.example.test/shared"}) is True

    # Corrupt L2 blob payload must be rejected and never poison L1
    corrupt_svc = _FakeBlobService()
    corrupt_svc.store[("outputs", f"acquire-cache/{key[:2]}/{key}.meta.json")] = fake_svc.store[
        ("outputs", f"acquire-cache/{key[:2]}/{key}.meta.json")
    ]
    corrupt_svc.store[("outputs", f"acquire-cache/{key[:2]}/{key}.bin")] = b"corrupted-l2-bytes"
    corrupt_dir = tmp_path / "l1_corrupt_l2"
    c_corrupt = AcquireCache(corrupt_dir, mode="readwrite", blob_account="validacct123")
    c_corrupt._blob_svc = corrupt_svc
    assert c_corrupt.get(key) is None
    assert not (corrupt_dir / key[:2] / f"{key}.bin").exists()

    # Expired L2 blob must be rejected and never poison L1
    expired_svc = _FakeBlobService()
    expired_meta = json.loads(fake_svc.store[("outputs", f"acquire-cache/{key[:2]}/{key}.meta.json")].decode("utf-8"))
    expired_meta["cached_at_epoch"] = time.time() - 999999
    expired_svc.store[("outputs", f"acquire-cache/{key[:2]}/{key}.meta.json")] = json.dumps(expired_meta).encode("utf-8")
    expired_svc.store[("outputs", f"acquire-cache/{key[:2]}/{key}.bin")] = b"shared-payload"
    expired_dir = tmp_path / "l1_expired_l2"
    c_expired = AcquireCache(expired_dir, mode="readwrite", default_ttl_s=60, blob_account="validacct123")
    c_expired._blob_svc = expired_svc
    assert c_expired.get(key) is None
    assert not (expired_dir / key[:2] / f"{key}.bin").exists()

    # Auth/connection error in _get_blob_service sets a 300s cooldown so repeated calls don't hang
    attempts = {"n": 0}

    def _boom_service(_acct: str) -> Any:
        attempts["n"] += 1
        raise RuntimeError("credential unavailable")

    fake_rs = type("_FakeRS", (), {"_service": staticmethod(_boom_service)})()
    monkeypatch.setitem(sys.modules, "scripts.results_store", fake_rs)
    c_cool = AcquireCache(tmp_path / "l1_cool", mode="readwrite", blob_account="validacct123")
    assert c_cool._get_blob_service() is None
    assert c_cool._get_blob_service() is None
    assert attempts["n"] == 1
    assert c_cool._blob_retry_after > time.monotonic()


# ---------------------------------------------------------------------------
# 4. scripts/seed_acquire_cache.py
# ---------------------------------------------------------------------------


def test_seed_acquire_cache_filters_and_cli(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    run_dir = tmp_path / "runs" / "case_alpha" / "data_collected"
    run_dir.mkdir(parents=True)
    cache_dir = tmp_path / "cache_out"

    def _write(name: str, data: bytes) -> tuple[str, str]:
        p = run_dir / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
        return name, _sha256(data)

    raw_bytes = b'{"value":[{"year":2019,"val":42}]}'
    raw_fn, raw_sha = _write("raw_api.json", raw_bytes)
    sealed_fn, sealed_sha = _write("sealed.csv", b"year,val\n2018,1\n")
    rawsha_fn, rawsha_sha = _write("rawsha_only.csv", b"year,val\n2018,2\n")
    derived_fn, derived_sha = _write("derived_tbl.csv", b"a,b\n1,2\n")
    html_tbl_fn, html_tbl_sha = _write("html_table1.csv", b"a,b\n3,4\n")
    ft_tbl_fn, ft_tbl_sha = _write("ft_table1.csv", b"a,b\n5,6\n")
    parsed_fn, parsed_sha = _write("parsed.csv", b"a,b\n7,8\n")
    mismatch_fn, _ = _write("corrupt.csv", b"actual-disk-bytes")
    non_http_fn, non_http_sha = _write("local_copy.csv", b"x,y\n1,2\n")
    excl_fn, excl_sha = _write("excluded_paper.xml", b"<article/>")

    target_outside = tmp_path / "external.csv"
    target_outside.write_bytes(b"secret,data\n1,2\n")
    sym_path = run_dir / "sym_link.csv"
    sym_path.symlink_to(target_outside)

    recent_ts = _recent_iso(hours_ago=4)
    entries = [
        {
            "filename": raw_fn,
            "source": "Open Indicator REST API",
            "source_url": "https://api.example.test/v1/series?format=json&id=42",
            "sha256": raw_sha,
            "retrieved_at": recent_ts,
            "description": "Raw JSON payload from open REST API",
        },
        {
            "filename": sealed_fn,
            "source": "Open Indicator REST API",
            "source_url": "https://api.example.test/v1/sealed.csv",
            "sha256": sealed_sha,
            "preholdout_sealed": True,
            "description": "Raw CSV (later holdout sealed)",
        },
        {
            "filename": rawsha_fn,
            "source": "Open Indicator REST API",
            "source_url": "https://api.example.test/v1/rawsha.csv",
            "sha256": rawsha_sha,
            "raw_sha256": "0" * 64,
            "description": "Raw CSV with raw_sha256 set",
        },
        {
            "filename": derived_fn,
            "source": "Derived summary table",
            "source_url": "https://api.example.test/v1/source_page",
            "sha256": derived_sha,
            "description": "Summary metrics",
        },
        {
            "filename": html_tbl_fn,
            "source": "Open Report (HTML Table Extraction)",
            "source_url": "https://reports.example.test/report.html",
            "sha256": html_tbl_sha,
            "description": "Table 1",
        },
        {
            "filename": ft_tbl_fn,
            "source": "Open-Access Full-Text Table Extraction",
            "source_url": "https://archive.example.test/doc.xml",
            "sha256": ft_tbl_sha,
            "description": "Table 2",
        },
        {
            "filename": parsed_fn,
            "source": "Open Report",
            "source_url": "https://reports.example.test/doc.pdf",
            "sha256": parsed_sha,
            "description": "Parsed and digitized rows from report PDF",
        },
        {
            "filename": mismatch_fn,
            "source": "Open Indicator REST API",
            "source_url": "https://api.example.test/v1/corrupt.csv",
            "sha256": "f" * 64,
            "description": "Corrupted download",
        },
        {
            "filename": "sym_link.csv",
            "source": "Open Indicator REST API",
            "source_url": "https://api.example.test/v1/symlink.csv",
            "sha256": _sha256(b"secret,data\n1,2\n"),
            "description": "Symlinked file must be skipped",
        },
        {
            "filename": non_http_fn,
            "source": "Local Disk Copy",
            "source_url": "file:///tmp/local_copy.csv",
            "sha256": non_http_sha,
            "description": "Local file URI",
        },
        {
            "filename": excl_fn,
            "source": "Blinded Study Archive",
            "source_url": "https://archive.example.test/blinded_study_99.xml",
            "sha256": excl_sha,
            "description": "Should be skipped by exclude regex",
        },
    ]
    manifest = {"files": entries, "datasets": entries}
    (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    dry = seed_acquire_cache.seed_from_roots(
        [tmp_path / "runs"], cache_dir=cache_dir, exclude_regex=r"blinded_study", dry_run=True
    )
    assert dry["scanned"] == len(entries)
    assert dry["seeded"] == 1
    assert dry["skipped_sealed"] == 2
    assert dry["skipped_derived"] == 4
    assert dry["skipped_mismatch"] == 2
    assert dry["skipped_non_http"] == 1
    assert dry["skipped_excluded"] == 1
    assert dry["bytes_seeded"] == len(raw_bytes)
    assert not cache_dir.exists()

    rc = seed_acquire_cache.main([
        "--roots", str(tmp_path / "runs"),
        "--cache-dir", str(cache_dir),
        "--exclude-regex", "blinded_study",
    ])
    assert rc == 0
    cli_summary = json.loads(capsys.readouterr().out)
    assert cli_summary == dry

    ro = AcquireCache(cache_dir, mode="readonly")
    key = make_cache_key("GET", "https://api.example.test/v1/series", params={"id": "42", "format": "json"})
    got = ro.get(key)
    assert got is not None
    assert got[0] == raw_bytes
    assert got[1]["source"] == "Open Indicator REST API"
    assert got[1]["content_type"] == "application/json"


def test_seed_acquire_cache_excludes_vaults_sealed_audits_magic_mismatches_and_conflicts(tmp_path: Path) -> None:
    root = tmp_path / "archive"

    def _make_run(rel: str, entries_with_bytes: list[tuple[dict[str, Any], bytes]], seal_audit: dict[str, Any] | None = None) -> None:
        run_base = root / rel
        dc = run_base / "data_collected"
        dc.mkdir(parents=True, exist_ok=True)
        man_items: list[dict[str, Any]] = []
        for item, data in entries_with_bytes:
            fp = dc / item["filename"]
            fp.parent.mkdir(parents=True, exist_ok=True)
            fp.write_bytes(data)
            rec = dict(item)
            rec.setdefault("sha256", _sha256(data))
            man_items.append(rec)
        (dc / "manifest.json").write_text(json.dumps({"files": man_items}, indent=2), encoding="utf-8")
        if seal_audit is not None:
            out = run_base / "output"
            out.mkdir(parents=True, exist_ok=True)
            (out / "holdout_seal_audit.json").write_text(json.dumps(seal_audit), encoding="utf-8")

    # 1. Private vaults & checkpoints & state trees MUST NEVER be descended into
    for private_sub in ("state/sealed_vault/r1", "checkpoints/calibration_review/r2", "data_preholdout_stripped/r3", "tmp/r4"):
        _make_run(
            private_sub,
            [(
                {"filename": "secret.csv", "source_url": f"https://api.example.test/{private_sub}.csv", "retrieved_at": _recent_iso(1)},
                b"year,val\n2025,999\n",
            )],
        )

    # 2. Sibling output/holdout_seal_audit.json reporting sealed MUST skip entire manifest
    _make_run(
        "sealed_run_a",
        [({"filename": "s1.csv", "source_url": "https://api.example.test/sealed_a.csv", "retrieved_at": _recent_iso(1)}, b"y,v\n1,2\n")],
        seal_audit={"currently_sealed": True, "seal_status": "sealed"},
    )
    _make_run(
        "sealed_run_b",
        [({"filename": "s2.csv", "source_url": "https://api.example.test/sealed_b.csv", "retrieved_at": _recent_iso(1)}, b"y,v\n1,2\n")],
        seal_audit={"currently_sealed": False, "seal_status": "sealed"},
    )

    # 3. Unlocked run with mixed valid raw, bad magic, wrappers, POST-only, bare-root, and intra-manifest conflict
    gz_valid = gzip.compress(b"col1,col2\n1,2\n")
    pdf_valid = b"%PDF-1.7\n1 0 obj\n<<>>\nendobj\n"
    _make_run(
        "clean_run",
        [
            # Valid gzip matching .csv.gz
            ({"filename": "ok.csv.gz", "source_url": "https://data.example.test/ok.csv.gz", "retrieved_at": _recent_iso(2)}, gz_valid),
            # Valid PDF matching .pdf
            ({"filename": "ok.pdf", "source_url": "https://data.example.test/ok.pdf", "retrieved_at": _recent_iso(2)}, pdf_valid),
            # Bad magic: .csv.gz URL with plain CSV bytes
            ({"filename": "unpacked.csv", "source_url": "https://data.example.test/bad.csv.gz", "retrieved_at": _recent_iso(2)}, b"a,b\n1,2\n"),
            # Bad magic: .pdf URL with extracted CSV bytes (no derived text!)
            ({"filename": "tbl.csv", "source_url": "https://data.example.test/report.pdf", "retrieved_at": _recent_iso(2)}, b"a,b\n1,2\n"),
            # Bad magic: .xlsx URL with non-PK bytes
            ({"filename": "sheet.xlsx", "source_url": "https://data.example.test/book.xlsx", "retrieved_at": _recent_iso(2)}, b"not-a-zip"),
            # Bad format: .html / /article/ URL saved as .csv or non-HTML JSON
            ({"filename": "from_html.csv", "source_url": "https://portal.example.test/page.html", "retrieved_at": _recent_iso(2)}, b"a,b\n1,2\n"),
            ({"filename": "from_art.json", "source_url": "https://journal.example.test/article/1234", "retrieved_at": _recent_iso(2)}, b'{"a":1}'),
            # Bare root URL for .csv
            ({"filename": "root_dump.csv", "source_url": "https://portal.example.test/", "retrieved_at": _recent_iso(2)}, b"a,b\n1,2\n"),
            # Synthesized JSON wrappers
            ({"filename": "paged.json", "source_url": "https://api.example.test/paged.json", "retrieved_at": _recent_iso(2)}, b'{"PagesFetched":3,"items":[]}'),
            ({"filename": "search.json", "source_url": "https://api.example.test/search.json", "retrieved_at": _recent_iso(2)}, b'{"query":"x","n_kept":1,"results":[]}'),
            # Explicit provenance rejections: raw_http=False, http_method=POST, POST-only URL
            ({"filename": "nonraw.csv", "source_url": "https://api.example.test/nonraw.csv", "raw_http": False, "retrieved_at": _recent_iso(2)}, b"a,b\n1,2\n"),
            ({"filename": "post1.json", "source_url": "https://api.example.test/query", "http_method": "POST", "retrieved_at": _recent_iso(2)}, b'{"v":1}'),
            ({"filename": "post2.json", "source_url": "https://api.scb.se/OV0104/v1/doris/table", "retrieved_at": _recent_iso(2)}, b'{"v":2}'),
            # Conflicting SHA-256 hashes for the same URL within one manifest
            ({"filename": "dup1.csv", "source_url": "https://api.example.test/conflict.csv", "retrieved_at": _recent_iso(2)}, b"x,y\n1,10\n"),
            ({"filename": "dup2.csv", "source_url": "https://api.example.test/conflict.csv", "retrieved_at": _recent_iso(1)}, b"x,y\n1,20\n"),
        ],
        seal_audit={"currently_sealed": False, "seal_status": "unlocked"},
    )

    manifests = seed_acquire_cache.find_manifests([root])
    assert len(manifests) == 1
    assert manifests[0].parent.parent.name == "clean_run"

    cache_dir = tmp_path / "cache_hardened"
    counts = seed_acquire_cache.seed_from_roots([root], cache_dir=cache_dir)
    assert counts["seeded"] == 2
    assert counts["skipped_conflict"] == 2
    assert counts["skipped_mismatch"] == 5
    assert counts["skipped_derived"] == 6
    assert counts["failed_writes"] == 0

    ro = AcquireCache(cache_dir, mode="readonly")
    assert ro.get(make_cache_key("GET", "https://data.example.test/ok.csv.gz"))[0] == gz_valid  # type: ignore[index]
    assert ro.get(make_cache_key("GET", "https://data.example.test/ok.pdf"))[0] == pdf_valid  # type: ignore[index]
    assert ro.get(make_cache_key("GET", "https://api.example.test/conflict.csv")) is None


def test_seed_acquire_cache_newest_wins_real_epoch_and_write_failure_counting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "multi"
    url = "https://api.example.test/v1/panel.csv"
    old_data = b"year,val\n2019,1\n"
    new_data = b"year,val\n2019,2\n"
    older_ts = _recent_iso(hours_ago=48)
    newer_ts = _recent_iso(hours_ago=1)

    for run_name, payload, ts in (("run_01_old", old_data, older_ts), ("run_02_new", new_data, newer_ts)):
        dc = root / run_name / "data_collected"
        dc.mkdir(parents=True)
        (dc / "panel.csv").write_bytes(payload)
        (dc / "manifest.json").write_text(
            json.dumps([{
                "filename": "panel.csv",
                "source": "Open Registry",
                "source_url": url,
                "sha256": _sha256(payload),
                "retrieved_at": ts,
            }]),
            encoding="utf-8",
        )

    cache_dir = tmp_path / "cache_newest"
    dry = seed_acquire_cache.seed_from_roots([root], cache_dir=cache_dir, dry_run=True)
    assert dry["scanned"] == 2 and dry["seeded"] == 1 and dry["skipped_older"] == 1
    assert dry["bytes_seeded"] == len(new_data)

    live = seed_acquire_cache.seed_from_roots([root], cache_dir=cache_dir, dry_run=False)
    assert live == dry

    ro = AcquireCache(cache_dir, mode="readonly")
    hit = ro.get(make_cache_key("GET", url))
    assert hit is not None and hit[0] == new_data
    expected_ep = datetime.fromisoformat(newer_ts.replace("Z", "+00:00")).timestamp()
    assert abs(hit[1]["cached_at_epoch"] - expected_ep) < 1.0

    # Re-seeding ONLY the older run must preserve the newer L1 entry and increment skipped_older
    reseed_old = seed_acquire_cache.seed_from_roots([root / "run_01_old"], cache_dir=cache_dir)
    assert reseed_old["seeded"] == 0 and reseed_old["skipped_older"] == 1 and reseed_old["failed_writes"] == 0
    assert ro.get(make_cache_key("GET", url))[0] == new_data  # type: ignore[index]

    # When writes fail (e.g. cache locked by V3_SEAL_ACTIVE), failed_writes increments and seeded stays 0
    monkeypatch.setenv("V3_SEAL_ACTIVE", "1")
    fail_counts = seed_acquire_cache.seed_from_roots([root], cache_dir=tmp_path / "cache_locked")
    assert fail_counts["seeded"] == 0
    assert fail_counts["bytes_seeded"] == 0
    assert fail_counts["failed_writes"] == 1


def test_seed_acquire_cache_pure_stdlib_import_without_third_party_packages() -> None:
    """scripts/seed_acquire_cache.py and v3.lib.acquire_cache must run with zero requests/numpy/matplotlib."""
    probe = (
        "import importlib.abc, sys\n"
        "BLOCKED = {'requests', 'numpy', 'scipy', 'pandas', 'matplotlib', 'yaml'}\n"
        "class _Block(importlib.abc.MetaPathFinder):\n"
        "    def find_spec(self, fullname, path, target=None):\n"
        "        if fullname.split('.', 1)[0] in BLOCKED:\n"
        "            raise ImportError(f'blocked third-party import: {fullname}')\n"
        "        return None\n"
        "sys.meta_path.insert(0, _Block())\n"
        f"sys.path.insert(0, {str(REPO_ROOT)!r})\n"
        "import v3.lib.acquire_cache as ac\n"
        "import scripts.seed_acquire_cache as sc\n"
        "assert len(ac.make_cache_key('GET', 'https://example.org/a')) == 64\n"
        "assert callable(sc.seed_from_roots)\n"
        "print('STDLIB_OK')\n"
    )
    cp = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, check=True)
    assert "STDLIB_OK" in cp.stdout


def test_seed_acquire_cache_cli_subprocess_and_edge_cases(tmp_path: Path) -> None:
    run_dir = tmp_path / "run_b" / "data_collected"
    run_dir.mkdir(parents=True)
    cache_dir = tmp_path / "cache_sub"
    outside = tmp_path / "outside.csv"
    outside.write_bytes(b"outside")

    ok_bytes = b"id,value\n1,99\n"
    (run_dir / "raw.csv").write_bytes(ok_bytes)
    (run_dir / "compiled.csv").write_bytes(b"c,d\n1,2\n")
    (run_dir / "excl_desc.csv").write_bytes(b"e,f\n1,2\n")

    manifest = [
        {
            "filename": "data_collected/raw.csv",
            "source": "Open Data Portal",
            "url": "http://data.example.test/raw.csv",
            "sha256": _sha256(ok_bytes),
            "description": "Raw CSV via url field with legacy data_collected/ prefix",
        },
        {
            "filename": "../../outside.csv",
            "source": "Open Data Portal",
            "source_url": "https://data.example.test/escape.csv",
            "sha256": _sha256(b"outside"),
            "description": "Path traversal must be rejected",
        },
        {
            "filename": "compiled.csv",
            "source": "Compiled National Series",
            "source_url": "https://data.example.test/compiled.csv",
            "sha256": _sha256(b"c,d\n1,2\n"),
            "description": "Compiled table",
        },
        {
            "filename": "excl_desc.csv",
            "source": "Open Data Portal",
            "source_url": "https://data.example.test/ok.csv",
            "sha256": _sha256(b"e,f\n1,2\n"),
            "description": "Contains RESTRICTED_TOKEN in description",
        },
    ]
    (run_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "seed_acquire_cache.py"),
            "--roots",
            str(tmp_path / "run_b"),
            str(tmp_path / "does_not_exist"),
            "--cache-dir",
            str(cache_dir),
            "--exclude-regex",
            "restricted_token",
        ],
        cwd=str(tmp_path),
        capture_output=True,
        text=True,
        check=True,
    )
    summary = json.loads(proc.stdout)
    assert summary["scanned"] == 4
    assert summary["seeded"] == 1
    assert summary["skipped_mismatch"] == 1
    assert summary["skipped_derived"] == 1
    assert summary["skipped_excluded"] == 1
    assert summary["bytes_seeded"] == len(ok_bytes)

    ro = AcquireCache(cache_dir, mode="readonly")
    hit = ro.get(make_cache_key("GET", "http://data.example.test/raw.csv"))
    assert hit is not None and hit[0] == ok_bytes


# ---------------------------------------------------------------------------
# 5. Python 3.10 AST compatibility & zero-domain-literal guardrails
# ---------------------------------------------------------------------------


def test_python310_ast_and_zero_domain_literals() -> None:
    forbidden = re.compile(
        r"\b(dengue|malaria|measles|tuberculosis|gonorrhea|gonorrhoeae|lenacapavir|"
        r"nirsevimab|palivizumab|rsvpref|tak-?003|m72|nigeria|ethiopia|pakistan|brazil)\b",
        re.I,
    )
    for rel in (
        "v3/lib/__init__.py",
        "v3/lib/acquire_cache.py",
        "scripts/seed_acquire_cache.py",
        "tests/test_v4_acquire_cache.py",
    ):
        src = (REPO_ROOT / rel).read_text(encoding="utf-8")
        ast.parse(src, filename=rel, feature_version=(3, 10))
        if rel != "tests/test_v4_acquire_cache.py":
            m = forbidden.search(src)
            assert m is None, f"Forbidden domain literal {m.group(0)!r} found in {rel}"
