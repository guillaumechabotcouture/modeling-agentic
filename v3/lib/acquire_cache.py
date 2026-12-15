"""Content-addressed, URL/request-keyed local + optional Azure Blob L2 HTTP cache."""
from __future__ import annotations

import hashlib
import ipaddress
import json
import math
import os
import re
import socket
import stat
import sys
import tempfile
import threading
import time
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import parse_qsl, urlencode, urljoin, urlsplit, urlunsplit

DEFAULT_CACHE_DIR = Path.home() / ".cache" / "modeling-agentic" / "acquire"
DEFAULT_BLOB_PREFIX = "outputs/acquire-cache"
_VALID_MODES = frozenset({"readwrite", "readonly", "off"})
_KEY_RE = re.compile(r"^[A-Za-z0-9_-]{4,128}$")
_BLOB_ACCOUNT_RE = re.compile(r"^[a-z0-9]{3,24}$")
_SENSITIVE_HEADERS = frozenset({
    "authorization",
    "cookie",
    "set-cookie",
    "proxy-authorization",
    "x-api-key",
    "x-auth-token",
})
_SENSITIVE_QUERY_PARAMS = frozenset({
    "token",
    "api_key",
    "apikey",
    "key",
    "access_token",
    "sig",
    "signature",
    "auth",
    "password",
    "secret",
})
_BLOCKED_METADATA_HOSTS = frozenset({
    "169.254.169.254",
    "100.100.100.200",
    "metadata.google.internal",
    "metadata.goog",
    "metadata.azure.internal",
    "instance-data",
    "fd00:ec2::254",
})
_BLOCKED_METADATA_IPS = frozenset({
    ipaddress.ip_address("169.254.169.254"),
    ipaddress.ip_address("100.100.100.200"),
    ipaddress.ip_address("fd00:ec2::254"),
})


class SSRFBlockedError(ValueError):
    """Raised when an HTTP fetch or redirect targets a disallowed scheme, metadata host, or link-local IP."""


def _check_safe_ip(ip_obj: ipaddress.IPv4Address | ipaddress.IPv6Address, label: str) -> None:
    ip = getattr(ip_obj, "ipv4_mapped", None) or ip_obj
    if ip in _BLOCKED_METADATA_IPS or ip.is_link_local or ip.is_unspecified or ip.is_multicast:
        raise SSRFBlockedError(f"Blocked cloud metadata or link-local/non-routable IP in acquire: {label!r}")


def _assert_safe_fetch_url(url: str, *, resolve_dns: bool = False) -> None:
    """Block non-HTTP(S) schemes and cloud instance-metadata / link-local endpoints (defense-in-depth SSRF guard)."""
    parts = urlsplit(str(url or "").strip())
    scheme = (parts.scheme or "").lower()
    if scheme not in ("http", "https"):
        raise SSRFBlockedError(f"Blocked non-HTTP(S) URL scheme in acquire: {scheme!r}")
    host = (parts.hostname or "").strip().lower().rstrip(".")
    if not host:
        raise SSRFBlockedError("Blocked URL with empty hostname in acquire")
    if host in _BLOCKED_METADATA_HOSTS:
        raise SSRFBlockedError(f"Blocked cloud metadata host in acquire: {host!r}")
    # Direct IP literal (including canonicalizing non-compressed IPv6 & IPv4-mapped IPv6)
    try:
        _check_safe_ip(ipaddress.ip_address(host), host)
        return
    except SSRFBlockedError:
        raise
    except ValueError:
        pass
    # Non-canonical numeric IPv4 literals (decimal/octal/hex/short forms like 2852039166 or 0xa9.0xfe.0xa9.0xfe)
    try:
        packed = socket.inet_aton(host)
        _check_safe_ip(ipaddress.IPv4Address(packed), host)
        return
    except OSError:
        pass
    if resolve_dns:
        try:
            infos = socket.getaddrinfo(host, parts.port or (443 if scheme == "https" else 80), type=socket.SOCK_STREAM)
        except OSError:
            return
        for _fam, _type, _proto, _canon, sockaddr in infos:
            try:
                _check_safe_ip(ipaddress.ip_address(sockaddr[0]), f"{host}->{sockaddr[0]}")
            except SSRFBlockedError:
                raise
            except ValueError:
                pass


def _request_with_safe_redirects(
    req_fn: Any, method: str, url: str, *, params: Any = None, json_body: Any = None, data: Any = None,
    headers: dict[str, str] | None = None, timeout: int = 30, max_redirects: int = 5,
) -> Any:
    """Invoke `requests.request` (preserving cookies via a Session when unmocked) with hop-by-hop SSRF validation on 3xx redirects."""
    cur_url, cur_method, cur_params, cur_json, cur_data = url, method, params, json_body, data
    cur_hdrs = dict(headers or {})
    sess: Any = None
    call_fn = req_fn
    if getattr(req_fn, "__module__", "") == "requests.api":
        import requests as _req
        sess = _req.Session()
        call_fn = sess.request
    try:
        for _ in range(max_redirects + 1):
            _assert_safe_fetch_url(cur_url, resolve_dns=True)
            r = call_fn(
                cur_method, cur_url, params=cur_params, json=cur_json, data=cur_data,
                headers=cur_hdrs, timeout=timeout, allow_redirects=False,
            )
            status = int(getattr(r, "status_code", 200))
            loc = (getattr(r, "headers", None) or {}).get("Location") or (getattr(r, "headers", None) or {}).get("location")
            if status in (301, 302, 303, 307, 308) and loc:
                next_url = urljoin(cur_url, str(loc).strip())
                _assert_safe_fetch_url(next_url, resolve_dns=True)
                if (urlsplit(next_url).netloc or "").lower() != (urlsplit(cur_url).netloc or "").lower():
                    cur_hdrs = {k: v for k, v in cur_hdrs.items() if k.strip().lower() not in _SENSITIVE_HEADERS}
                if status in (301, 302, 303) and cur_method not in ("GET", "HEAD"):
                    cur_method, cur_json, cur_data = "GET", None, None
                cur_url, cur_params = next_url, None
                continue
            final_u = getattr(r, "url", None)
            if final_u and str(final_u) != cur_url:
                _assert_safe_fetch_url(str(final_u), resolve_dns=False)
            return r
        raise ValueError(f"Too many redirects (>{max_redirects}) for url: {url!r}")
    finally:
        if sess is not None:
            sess.close()
_DEFAULT_CACHE_LOCK = threading.Lock()
_DEFAULT_CACHES: dict[tuple[str, str, str, str], AcquireCache] = {}


def _is_seal_locked() -> bool:
    """Return True whenever host holdout sealing or explicit cache lock forbids cache use."""
    return (
        os.environ.get("V3_SEAL_ACTIVE", "").strip() == "1"
        or os.environ.get("MA_ACQUIRE_CACHE_LOCKED", "").strip() == "1"
    )


def _redact_headers(headers: Mapping[str, Any] | None) -> dict[str, str]:
    """Return a copy of HTTP headers with credential/session headers stripped (case-insensitive)."""
    if not isinstance(headers, Mapping):
        return {}
    out: dict[str, str] = {}
    for k, v in headers.items():
        ks = str(k)
        if ks.strip().lower() in _SENSITIVE_HEADERS:
            continue
        out[ks] = str(v)
    return out


def _redact_url(url: str) -> str:
    """Redact credential query parameters and netloc userinfo before persisting URLs to metadata."""
    raw = str(url or "").strip()
    if not raw:
        return ""
    parts = urlsplit(raw)
    netloc = parts.netloc
    if "@" in netloc:
        _, hostport = netloc.rsplit("@", 1)
        netloc = f"REDACTED@{hostport}"
    query = parts.query
    query_changed = False
    if query:
        q_items = parse_qsl(query, keep_blank_values=True)
        redacted_q: list[tuple[str, str]] = []
        for k, v in q_items:
            if k.strip().lower() in _SENSITIVE_QUERY_PARAMS:
                redacted_q.append((k, "REDACTED"))
                query_changed = True
            else:
                redacted_q.append((k, v))
        if query_changed:
            query = urlencode(redacted_q)
    if not query_changed and netloc == parts.netloc:
        return raw
    return urlunsplit((parts.scheme, netloc, parts.path, query, parts.fragment))


def _append_params_to_url(url: str, params: Mapping[str, Any] | None) -> str:
    """Append non-None query params onto url for canonical metadata persistence."""
    raw = str(url or "").strip()
    if not params:
        return raw
    parts = urlsplit(raw)
    q_items = list(parse_qsl(parts.query, keep_blank_values=True))
    for k, v in params.items():
        if v is None:
            continue
        vals = v if isinstance(v, (list, tuple)) else (v,)
        q_items.extend((str(k), str(sub)) for sub in vals if sub is not None)
    return urlunsplit((parts.scheme, parts.netloc, parts.path, urlencode(q_items), parts.fragment))


def make_cache_key(
    method: str,
    url: str,
    params: Mapping[str, Any] | None = None,
    body: bytes | str | Mapping[str, Any] | None = None,
    *,
    body_kind: str = "",
    accept: str = "",
    cache_scope: str = "",
) -> str:
    """Return a canonical 64-char SHA-256 hex digest keyed strictly by HTTP request."""
    norm_method = (method or "GET").strip().upper()
    parts = urlsplit(str(url or "").strip())
    if "@" in parts.netloc:
        userinfo, hostport = parts.netloc.rsplit("@", 1)
        netloc = f"{userinfo}@{hostport.lower()}"
    else:
        netloc = parts.netloc.lower()

    q_items = list(parse_qsl(parts.query, keep_blank_values=True))
    if params:
        for k, v in params.items():
            if v is not None:
                vals = v if isinstance(v, (list, tuple)) else (v,)
                q_items.extend((str(k), str(sub)) for sub in vals if sub is not None)
    q_items.sort()
    norm_url = urlunsplit((parts.scheme.lower(), netloc, parts.path, urlencode(q_items), ""))

    if body is None:
        body_bytes = b""
    elif isinstance(body, Mapping):
        body_bytes = json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    elif isinstance(body, str):
        body_bytes = body.encode("utf-8")
    elif isinstance(body, (bytes, bytearray, memoryview)):
        body_bytes = bytes(body)
    else:
        body_bytes = str(body).encode("utf-8")

    bk = str(body_kind or "").strip().lower()
    ac = str(accept or "").strip().lower()
    cs = str(cache_scope or "").strip().lower()
    hdr_fields = [norm_method, norm_url, bk, ac, cs] if (bk or ac or cs) else [norm_method, norm_url]
    hdr = json.dumps(hdr_fields, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(hdr + b"\x00" + body_bytes).hexdigest()


def _coerce_cache_dir(cache_dir: str | Path | None) -> Path:
    if cache_dir is not None:
        raw_s = str(cache_dir).strip()
        return Path(raw_s).expanduser() if raw_s else DEFAULT_CACHE_DIR
    env_s = os.environ.get("MA_ACQUIRE_CACHE_DIR", "").strip()
    return Path(env_s).expanduser() if env_s else DEFAULT_CACHE_DIR


def _collect_forbidden_dirs(forbidden_parents: Sequence[str | Path] | None = None) -> list[Path]:
    raw_items: list[str | Path] = list(forbidden_parents or ())
    env_forb = os.environ.get("MA_ACQUIRE_FORBIDDEN_DIRS", "")
    if env_forb:
        raw_items.extend(part for part in env_forb.split(os.pathsep) if part.strip())
    resolved: list[Path] = []
    for item in raw_items:
        s = str(item or "").strip()
        if not s:
            continue
        try:
            rp = Path(s).expanduser().resolve()
            if rp not in resolved:
                resolved.append(rp)
        except OSError:
            continue
    return resolved


def _is_inside_forbidden(raw_path: Path, forbidden_dirs: Sequence[Path]) -> bool:
    if not forbidden_dirs:
        return False
    try:
        resolved = raw_path.resolve()
    except OSError:
        return True
    return any(resolved == f_res or f_res in resolved.parents for f_res in forbidden_dirs)


def validate_cache_dir(path: str | Path, *, forbidden_dirs: Sequence[str | Path] = ()) -> Path:
    """Validate an acquire cache directory: reject empty strings, symlinks (pre-resolve), and forbidden dirs."""
    raw_s = str(path).strip() if path is not None else ""
    if not raw_s:
        raise ValueError("acquire_cache_dir must not be empty")
    raw_path = Path(raw_s).expanduser()
    if raw_path.is_symlink():
        raise ValueError(f"acquire_cache_dir must not be a symlink: {raw_path}")
    resolved = raw_path.resolve()
    for raw_f in forbidden_dirs:
        fs = str(raw_f or "").strip()
        if not fs:
            continue
        f_res = Path(fs).expanduser().resolve()
        if resolved == f_res or f_res in resolved.parents:
            raise ValueError(
                f"acquire_cache_dir ({resolved}) must not equal or lie inside protected directory ({f_res})"
            )
    return resolved


def _resolve_config(
    cache_dir: str | Path | None = None,
    mode: str | None = None,
    blob_account: str | None = None,
    blob_prefix: str | None = None,
    forbidden_parents: Sequence[str | Path] | None = None,
) -> tuple[str, Path, str, str]:
    eff_dir = _coerce_cache_dir(cache_dir)
    raw_pfx = (blob_prefix if blob_prefix is not None else os.environ.get("MA_ACQUIRE_BLOB_PREFIX", "")).strip().strip("/")
    eff_pfx = raw_pfx or DEFAULT_BLOB_PREFIX

    if _is_seal_locked():
        return "off", eff_dir, "", eff_pfx

    raw_mode_src = mode if mode is not None else os.environ.get("MA_ACQUIRE_CACHE")
    raw_mode = str(raw_mode_src or "").strip().lower()
    if not raw_mode:
        raw_mode = "readwrite"
    eff_mode = raw_mode if raw_mode in _VALID_MODES else "off"

    raw_acct = (blob_account if blob_account is not None else os.environ.get("MA_ACQUIRE_BLOB_ACCOUNT", "")).strip()
    eff_acct = raw_acct if _BLOB_ACCOUNT_RE.match(raw_acct) else ""

    if eff_dir.is_symlink() or _is_inside_forbidden(eff_dir, _collect_forbidden_dirs(forbidden_parents)):
        return "off", eff_dir, "", eff_pfx

    return eff_mode, eff_dir, eff_acct, eff_pfx


def _read_regular_bytes(path: Path) -> bytes | None:
    if path.is_symlink() or not path.is_file():
        return None
    fd = -1
    try:
        fd = os.open(str(path), os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            return None
        with os.fdopen(fd, "rb") as fh:
            fd = -1
            return fh.read()
    except OSError:
        return None
    finally:
        if fd >= 0:
            os.close(fd)


def _valid_epoch(val: Any) -> float | None:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return None
    f = float(val)
    return f if math.isfinite(f) else None


def _parse_iso_timestamp(
    val: Any,
    *,
    now: float | None = None,
    max_future_s: float = 60.0,
) -> tuple[float, str] | None:
    """Parse an ISO-8601 timestamp (Python 3.10 compatible) into `(epoch_s, utc_iso)` or None if invalid/future."""
    if not isinstance(val, str):
        return None
    s = val.strip()
    if not s:
        return None
    if s.endswith(("Z", "z")):
        s = s[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(s)
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    else:
        dt = dt.astimezone(timezone.utc)
    ep = dt.timestamp()
    if not math.isfinite(ep) or ep < 0.0:
        return None
    ref_now = time.time() if now is None else float(now)
    if ep > ref_now + max_future_s:
        return None
    return ep, dt.isoformat()


def _validate_entry(data: bytes | None, meta: Any, *, now: float, eff_ttl: int) -> bool:
    if not data or not isinstance(meta, dict):
        return False
    expected = str(meta.get("sha256") or "").lower()
    if len(expected) != 64 or hashlib.sha256(data).hexdigest() != expected:
        return False
    try:
        if int(meta.get("status_code", 200)) != 200:
            return False
    except (TypeError, ValueError):
        return False
    ep = _valid_epoch(meta.get("cached_at_epoch"))
    return ep is not None and ep <= (now + 300.0) and (now - ep) <= eff_ttl


class AcquireCache:
    """Thread-safe, atomic, symlink-safe local L1 + optional Azure Blob L2 HTTP cache."""

    def __init__(
        self,
        cache_dir: str | Path | None = None,
        *,
        mode: str | None = None,
        default_ttl_s: int = 30 * 86400,
        blob_account: str | None = None,
        blob_prefix: str | None = None,
        forbidden_parents: Sequence[str | Path] | None = None,
    ) -> None:
        self.mode, self.cache_dir, self.blob_account, self.blob_prefix = _resolve_config(
            cache_dir, mode, blob_account, blob_prefix, forbidden_parents=forbidden_parents
        )
        self.default_ttl_s = int(default_ttl_s)
        self._lock = threading.Lock()
        self._hits = self._misses = self._writes = self._blob_hits = self._blob_errors = 0
        self._blob_svc: Any = None
        self._blob_import_failed = False
        self._blob_retry_after = 0.0
        self._blob_warned = False
        self._last_blob_error = ""

    def _entry_paths(self, key: str) -> tuple[Path, Path, Path]:
        shard = self.cache_dir / key[:2]
        return shard, shard / f"{key}.bin", shard / f"{key}.meta.json"

    def _existing_valid_epoch_locked(self, bin_p: Path, meta_p: Path) -> float | None:
        meta_raw = _read_regular_bytes(meta_p)
        if meta_raw is None:
            return None
        bin_raw = _read_regular_bytes(bin_p)
        if not bin_raw:
            return None
        try:
            meta = json.loads(meta_raw.decode("utf-8"))
        except (UnicodeDecodeError, ValueError):
            return None
        if not isinstance(meta, dict):
            return None
        expected = str(meta.get("sha256") or "").lower()
        if len(expected) != 64 or hashlib.sha256(bin_raw).hexdigest() != expected:
            return None
        try:
            if int(meta.get("status_code", 200)) != 200:
                return None
        except (TypeError, ValueError):
            return None
        return _valid_epoch(meta.get("cached_at_epoch"))

    def has_newer_entry(self, key: str, candidate_epoch: float) -> bool:
        """Return True iff L1 holds a valid entry for key with a strictly newer cached_at_epoch."""
        if self.mode == "off" or _is_seal_locked() or not isinstance(key, str) or not _KEY_RE.match(key):
            return False
        cand_ep = _valid_epoch(candidate_epoch)
        if cand_ep is None:
            return False
        shard, bin_p, meta_p = self._entry_paths(key)
        with self._lock:
            if self.cache_dir.is_symlink() or shard.is_symlink():
                return False
            existing_ep = self._existing_valid_epoch_locked(bin_p, meta_p)
            return existing_ep is not None and existing_ep > cand_ep

    def _atomic_write_bytes(self, path: Path, payload: bytes) -> bool:
        if self.cache_dir.is_symlink():
            return False
        tmp_name: str | None = None
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            if path.parent.is_symlink() or path.is_symlink():
                return False
            fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
            with os.fdopen(fd, "wb") as fh:
                fh.write(payload)
            os.replace(tmp_name, path)
            tmp_name = None
            return True
        except OSError:
            return False
        finally:
            if tmp_name is not None:
                try:
                    os.unlink(tmp_name)
                except OSError:
                    pass

    def _get_blob_service(self) -> Any:
        if not self.blob_account or "/" not in self.blob_prefix or _is_seal_locked():
            return None
        with self._lock:
            if self._blob_import_failed:
                return None
            if self._blob_svc is not None:
                return self._blob_svc
            if self._blob_retry_after > time.monotonic():
                return None
            try:
                svc = None
                for mod_name in ("scripts.lib.results_store", "scripts.results_store"):
                    try:
                        rs = __import__(mod_name, fromlist=["_service"])
                        if hasattr(rs, "_service"):
                            svc = rs._service(self.blob_account)
                            break
                    except ImportError:
                        continue
                if svc is None:
                    from azure.identity import DefaultAzureCredential  # type: ignore[import-not-found]
                    from azure.storage.blob import BlobServiceClient  # type: ignore[import-not-found]
                    svc = BlobServiceClient(
                        f"https://{self.blob_account}.blob.core.windows.net",
                        credential=DefaultAzureCredential(exclude_interactive_browser_credential=True),
                        connection_timeout=10,
                        read_timeout=30,
                    )
                self._blob_svc = svc
                self._blob_retry_after = 0.0
                return svc
            except ImportError:
                self._blob_import_failed = True
                return None
            except Exception:
                self._blob_retry_after = time.monotonic() + 300.0
                return None

    def _maybe_warn_blob_error(self, op: str, exc: Exception) -> None:
        """Emit a single stderr warning for structural L2 errors (missing container / auth), ignoring normal cache misses."""
        err_code = str(getattr(exc, "error_code", "") or "")
        msg = f"{type(exc).__name__}: {exc}"
        low = f"{err_code} {msg}".lower()
        is_normal_miss = (
            isinstance(exc, KeyError)
            or ("blobnotfound" in low and "containernotfound" not in low)
            or (type(exc).__name__ == "ResourceNotFoundError" and "containernotfound" not in low)
        )
        if is_normal_miss:
            return
        with self._lock:
            self._blob_errors += 1
            self._last_blob_error = msg[:300]
            if self._blob_warned:
                return
            is_structural = any(
                tok in low
                for tok in (
                    "containernotfound",
                    "authorization",
                    "authentication",
                    "credential",
                    "403",
                    "401",
                    "invalidresource",
                    "invaliduri",
                )
            )
            if not is_structural:
                return
            self._blob_warned = True
        print(
            f"[acquire-cache] WARNING: L2 Azure Blob {op} failed for "
            f"{self.blob_account}/{self.blob_prefix} ({msg[:220]}); "
            f"falling back to local L1 / live HTTP. Check that the container exists "
            f"(e.g. {DEFAULT_BLOB_PREFIX!r}).",
            file=sys.stderr,
            flush=True,
        )

    def _blob_download(self, key: str, *, now: float, eff_ttl: int) -> tuple[bytes, dict[str, Any]] | None:
        svc = self._get_blob_service()
        if svc is None:
            return None
        container, _, pfx = self.blob_prefix.partition("/")
        try:
            def _dl(suffix: str, timeout: int) -> bytes:
                cl = svc.get_blob_client(container, f"{pfx}/{key[:2]}/{key}{suffix}")
                try:
                    return cl.download_blob(timeout=timeout).readall()
                except TypeError:
                    return cl.download_blob().readall()

            meta = json.loads(_dl(".meta.json", 15).decode("utf-8"))
            ep = _valid_epoch(meta.get("cached_at_epoch")) if isinstance(meta, dict) else None
            if ep is None or ep > (now + 300.0) or (now - ep) > eff_ttl:
                return None
            data = _dl(".bin", 30)
            return (data, meta) if _validate_entry(data, meta, now=now, eff_ttl=eff_ttl) else None
        except Exception as exc:
            self._maybe_warn_blob_error("download", exc)
            return None

    def _blob_upload(self, key: str, data: bytes, meta_bytes: bytes) -> None:
        svc = self._get_blob_service()
        if svc is None:
            return
        container, _, pfx = self.blob_prefix.partition("/")
        for suffix, payload in ((".bin", data), (".meta.json", meta_bytes)):
            try:
                cl = svc.get_blob_client(container, f"{pfx}/{key[:2]}/{key}{suffix}")
                try:
                    cl.upload_blob(payload, overwrite=True, timeout=30)
                except TypeError:
                    cl.upload_blob(payload, overwrite=True)
            except Exception as exc:
                self._maybe_warn_blob_error("upload", exc)
                return

    def get(self, key: str, *, ttl_s: int | None = None) -> tuple[bytes, dict[str, Any]] | None:
        if self.mode == "off" or _is_seal_locked():
            return None
        if not isinstance(key, str) or not _KEY_RE.match(key):
            with self._lock:
                self._misses += 1
            return None
        eff_ttl, now = (self.default_ttl_s if ttl_s is None else int(ttl_s)), time.time()
        shard, bin_p, meta_p = self._entry_paths(key)
        with self._lock:
            if not self.cache_dir.is_symlink() and not shard.is_symlink():
                meta_raw = _read_regular_bytes(meta_p)
                bin_raw = _read_regular_bytes(bin_p) if meta_raw is not None else None
                if meta_raw is not None and bin_raw is not None:
                    try:
                        meta = json.loads(meta_raw.decode("utf-8"))
                    except (UnicodeDecodeError, ValueError):
                        meta = None
                    if _validate_entry(bin_raw, meta, now=now, eff_ttl=eff_ttl):
                        self._hits += 1
                        out_meta = dict(meta)
                        out_meta["_cache_tier"] = "l1"
                        return bin_raw, out_meta
        if self.blob_account:
            l2 = self._blob_download(key, now=now, eff_ttl=eff_ttl)
            if l2 is not None:
                data, meta = l2
                meta_bytes = json.dumps(meta, indent=2, sort_keys=True, ensure_ascii=False).encode("utf-8")
                with self._lock:
                    if self.mode == "readwrite":
                        self._atomic_write_bytes(bin_p, data) and self._atomic_write_bytes(meta_p, meta_bytes)
                    self._hits += 1
                    self._blob_hits += 1
                out_meta = dict(meta)
                out_meta["_cache_tier"] = "l2_blob"
                return data, out_meta
        with self._lock:
            self._misses += 1
        return None

    def put(
        self,
        key: str,
        data: bytes,
        *,
        meta: Mapping[str, Any],
        preserve_newer: bool = False,
    ) -> bool:
        if self.mode != "readwrite" or _is_seal_locked() or not isinstance(key, str) or not _KEY_RE.match(key):
            return False
        if not isinstance(data, (bytes, bytearray, memoryview)) or len(data) == 0:
            return False
        try:
            if int(meta.get("status_code", 200)) != 200:
                return False
        except (TypeError, ValueError):
            return False
        raw = bytes(data)
        now_dt = datetime.now(timezone.utc)
        now_ep = now_dt.timestamp()
        rec: dict[str, Any] = dict(meta)

        if rec.get("cached_at_epoch") is not None:
            eff_ep = _valid_epoch(rec.get("cached_at_epoch"))
            if eff_ep is None:
                return False
            eff_utc = str(rec.get("cached_at_utc") or datetime.fromtimestamp(eff_ep, tz=timezone.utc).isoformat())
        elif str(rec.get("retrieved_at") or "").strip():
            parsed = _parse_iso_timestamp(str(rec.get("retrieved_at")), now=now_ep)
            if parsed is None:
                return False
            eff_ep, eff_utc = parsed
        else:
            eff_ep = now_ep
            eff_utc = str(rec.get("cached_at_utc") or now_dt.isoformat())

        url_val = _redact_url(str(rec.get("url") or ""))
        final_url_val = _redact_url(str(rec.get("final_url") or url_val))
        clean_headers = _redact_headers(rec.get("headers"))

        rec.update({
            "sha256": hashlib.sha256(raw).hexdigest(),
            "bytes": len(raw),
            "cached_at_epoch": eff_ep,
            "cached_at_utc": eff_utc,
            "url": url_val,
            "final_url": final_url_val,
            "status_code": 200,
            "content_type": str(rec.get("content_type") or ""),
            "headers": clean_headers,
            "from_wayback": bool(rec.get("from_wayback", False)),
        })
        meta_bytes = json.dumps(rec, indent=2, sort_keys=True, ensure_ascii=False).encode("utf-8")
        with self._lock:
            shard, bin_p, meta_p = self._entry_paths(key)
            if preserve_newer and not self.cache_dir.is_symlink() and not shard.is_symlink():
                existing_ep = self._existing_valid_epoch_locked(bin_p, meta_p)
                if existing_ep is not None and existing_ep > eff_ep:
                    return False
            if not (self._atomic_write_bytes(bin_p, raw) and self._atomic_write_bytes(meta_p, meta_bytes)):
                return False
            self._writes += 1
        if self.blob_account:
            self._blob_upload(key, raw, meta_bytes)
        return True

    def seed_entry(
        self,
        url: str,
        data: bytes,
        *,
        params: Mapping[str, Any] | None = None,
        source: str = "",
        retrieved_at: str = "",
        content_type: str = "",
        preserve_newer: bool = True,
    ) -> str:
        key = make_cache_key("GET", url, params)
        full_url = _append_params_to_url(str(url), params)
        ok = self.put(
            key,
            data,
            meta={
                "url": full_url,
                "final_url": full_url,
                "status_code": 200,
                "content_type": str(content_type or ""),
                "headers": {},
                "from_wayback": False,
                "source": str(source or ""),
                "retrieved_at": str(retrieved_at or ""),
            },
            preserve_newer=preserve_newer,
        )
        return key if ok else ""

    def stats(self) -> dict[str, Any]:
        with self._lock:
            return {
                "hits": self._hits,
                "misses": self._misses,
                "writes": self._writes,
                "blob_hits": self._blob_hits,
                "mode": self.mode,
                "cache_dir": str(self.cache_dir),
            }

    def l2_health(self) -> dict[str, Any]:
        with self._lock:
            return {
                "blob_account": self.blob_account,
                "blob_prefix": self.blob_prefix,
                "blob_errors": self._blob_errors,
                "last_blob_error": self._last_blob_error,
            }


def record_http_cache_event(event_dir: Path, resp: Any, *, eff_cache: Any | None) -> None:
    """Append a compact best-effort JSONL cache event outside data_dir for Stage-1 telemetry."""
    try:
        event_dir.mkdir(parents=True, exist_ok=True)
        fc = bool(getattr(resp, "from_cache", False))
        fw = bool(getattr(resp, "from_wayback", False))
        tier = str(getattr(resp, "cache_tier", "") or ("l1" if fc else "live"))
        ev = {
            "from_cache": fc,
            "from_wayback": fw,
            "tier": tier,
            "mode": str(getattr(eff_cache, "mode", "") or ""),
            "blob_account": str(getattr(eff_cache, "blob_account", "") or ""),
            "blob_prefix": str(getattr(eff_cache, "blob_prefix", "") or ""),
            "blob_errors": int(getattr(eff_cache, "_blob_errors", 0) or 0),
        }
        line = (json.dumps(ev, separators=(",", ":")) + "\n").encode("utf-8")
        ev_path = event_dir / "http_cache_events.jsonl"
        fd = os.open(str(ev_path), os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
        try:
            os.write(fd, line)
        finally:
            os.close(fd)
    except OSError:
        pass


def check_blob_container(
    blob_account: str,
    blob_prefix: str,
    *,
    service: Any | None = None,
) -> tuple[str, str]:
    """Validate `<container>/<prefix>` syntax and verify the Azure Blob container exists.

    Returns `(status, detail)` where status is one of:
      - `"ok"`: container exists and is reachable
      - `"invalid_prefix"`: missing `<container>/<prefix>` structure or invalid storage account
      - `"missing_container"`: Azure confirmed the container does not exist
      - `"unchecked"`: Azure SDK or credentials unavailable in this environment
    """
    acct = str(blob_account or "").strip()
    pfx_clean = str(blob_prefix or "").strip().strip("/")
    if not acct or not _BLOB_ACCOUNT_RE.match(acct):
        return "invalid_prefix", f"invalid Azure storage account: {acct!r}"
    if "/" not in pfx_clean:
        return (
            "invalid_prefix",
            f"blob prefix {blob_prefix!r} must include '<container>/<prefix>' (e.g. {DEFAULT_BLOB_PREFIX!r})",
        )
    container, _, sub = pfx_clean.partition("/")
    if not container or not sub:
        return (
            "invalid_prefix",
            f"blob prefix {blob_prefix!r} must include non-empty '<container>/<prefix>' (e.g. {DEFAULT_BLOB_PREFIX!r})",
        )
    svc = service
    if svc is None:
        try:
            for mod_name in ("scripts.lib.results_store", "scripts.results_store"):
                try:
                    rs = __import__(mod_name, fromlist=["_service"])
                    if hasattr(rs, "_service"):
                        svc = rs._service(acct)
                        break
                except ImportError:
                    continue
            if svc is None:
                from azure.identity import DefaultAzureCredential  # type: ignore[import-not-found]
                from azure.storage.blob import BlobServiceClient  # type: ignore[import-not-found]
                svc = BlobServiceClient(
                    f"https://{acct}.blob.core.windows.net",
                    credential=DefaultAzureCredential(exclude_interactive_browser_credential=True),
                    connection_timeout=10,
                    read_timeout=15,
                )
        except Exception as exc:
            return "unchecked", f"{type(exc).__name__}: {exc}"
    try:
        cc = svc.get_container_client(container)
        exists = bool(cc.exists())
        if not exists:
            return (
                "missing_container",
                f"container {container!r} does not exist on storage account {acct!r} "
                f"(expected e.g. {DEFAULT_BLOB_PREFIX!r})",
            )
        return "ok", f"{acct}/{pfx_clean}"
    except Exception as exc:
        low = f"{getattr(exc, 'error_code', '')} {exc}".lower()
        if "containernotfound" in low:
            return (
                "missing_container",
                f"container {container!r} does not exist on storage account {acct!r} "
                f"(expected e.g. {DEFAULT_BLOB_PREFIX!r})",
            )
        return "unchecked", f"{type(exc).__name__}: {exc}"


def get_default_cache() -> AcquireCache:
    """Return a process-cached AcquireCache keyed by active MA_ACQUIRE_* environment variables."""
    mode, cache_dir, blob_account, blob_prefix = _resolve_config()
    cfg_key = (mode, str(cache_dir), blob_account, blob_prefix)
    with _DEFAULT_CACHE_LOCK:
        cache = _DEFAULT_CACHES.get(cfg_key)
        if cache is None:
            cache = AcquireCache(cache_dir=cache_dir, mode=mode, blob_account=blob_account, blob_prefix=blob_prefix)
            _DEFAULT_CACHES[cfg_key] = cache
        return cache
