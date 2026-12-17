"""Read-only local loopback HTTP server for live-polling calibration dashboards (`--serve`)."""
from __future__ import annotations

import json
import socket
import threading
import time
import urllib.parse
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from v3._dashboard.common import _mask_secrets, _sanitize_json
from v3._dashboard.render import build_dashboard_payload, render_html_string

_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})



class _LiveDashboardHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True


class _LiveDashboardHTTPServerV6(_LiveDashboardHTTPServer):
    address_family = socket.AF_INET6


def create_live_server(
    *,
    app_dir: str | Path | None = None,
    log_dir: str | Path | None = None,
    title: str | None = None,
    sweep_dirs: list[str | Path] | None = None,
    sweeps_root: str | Path | None = None,
    max_runs: int = 16,
    host: str = "127.0.0.1",
    port: int = 8765,
    poll_interval_s: int = 15,
    cache_ttl_s: float = 2.0,
) -> tuple[_LiveDashboardHTTPServer, str]:
    """Create a read-only loopback HTTP server for live dashboard inspection.

    Returns `(server, url)`. Call `server.serve_forever()` to run and `server.shutdown(); server.server_close()` to stop.
    """
    bind_host = str(host or "127.0.0.1").strip()
    if bind_host not in _LOOPBACK_HOSTS:
        raise ValueError(
            f"Live dashboard server only binds to loopback hosts ({sorted(_LOOPBACK_HOSTS)}), got: {bind_host!r}"
        )
    if app_dir is None and not sweep_dirs and sweeps_root is None:
        raise ValueError("Provide at least one of app_dir, sweep_dirs, or sweeps_root")

    poll_s = max(2, int(poll_interval_s))
    ttl_s = max(0.0, float(cache_ttl_s))
    build_lock = threading.Lock()
    cache_state: dict[str, Any] = {"ts": 0.0, "payload": None}
    bound_info: dict[str, int] = {"port": int(port)}

    def _get_payload(force: bool = False) -> dict[str, Any]:
        min_refresh = min(0.25, ttl_s) if force else ttl_s
        now = time.monotonic()
        cached = cache_state["payload"]
        if cached is not None and (now - float(cache_state["ts"])) < min_refresh:
            return cached
        with build_lock:
            now2 = time.monotonic()
            cached2 = cache_state["payload"]
            if cached2 is not None and (now2 - float(cache_state["ts"])) < min_refresh:
                return cached2
            fresh = _sanitize_json(
                build_dashboard_payload(
                    app_dir=app_dir,
                    log_dir=log_dir,
                    title=title,
                    sweep_dirs=sweep_dirs,
                    sweeps_root=sweeps_root,
                    max_runs=max_runs,
                )
            )
            cache_state["payload"] = fresh
            cache_state["ts"] = time.monotonic()
            return fresh

    csp_hdr = (
        "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; "
        "connect-src 'self'; img-src data:; frame-ancestors 'none';"
    )

    def _validate_request_headers(
        route: str,
        req_headers: list[tuple[str, str]] | dict[str, str] | None,
    ) -> tuple[int, bytes] | None:
        if req_headers is None:
            return None
        pairs = list(req_headers.items()) if isinstance(req_headers, dict) else list(req_headers)
        host_vals = [str(v).strip().lower() for k, v in pairs if str(k).lower() == "host"]
        if len(host_vals) != 1 or not host_vals[0]:
            return 400, b'{"error":"invalid_host_header"}'
        p_num = bound_info["port"]
        allowed_hosts = {f"127.0.0.1:{p_num}", f"localhost:{p_num}", f"[::1]:{p_num}"}
        if p_num == 80:
            allowed_hosts.update({"127.0.0.1", "localhost", "[::1]"})
        if host_vals[0] not in allowed_hosts:
            return 403, b'{"error":"forbidden_host"}'
        if route.startswith("/api/"):
            allowed_origins = {f"http://{h}" for h in allowed_hosts}
            for k, v in pairs:
                kl = str(k).lower()
                vl = str(v).strip().lower()
                if kl == "origin" and vl and vl not in allowed_origins:
                    return 403, b'{"error":"forbidden_origin"}'
                if kl == "sec-fetch-site" and vl == "cross-site":
                    return 403, b'{"error":"forbidden_cross_site"}'
        return None

    def _dispatch(
        method: str,
        raw_path: str,
        req_headers: list[tuple[str, str]] | dict[str, str] | None = None,
    ) -> tuple[int, str, bytes, dict[str, str]]:
        headers = {
            "Cache-Control": "no-store",
            "X-Content-Type-Options": "nosniff",
            "Referrer-Policy": "no-referrer",
            "X-Frame-Options": "DENY",
        }
        if str(method).upper() not in ("GET", "HEAD"):
            return 405, "application/json; charset=utf-8", b'{"error":"method_not_allowed"}', headers
        target = str(raw_path or "")
        if not target.startswith("/") or target.startswith("//"):
            return 400, "application/json; charset=utf-8", b'{"error":"invalid_request_target"}', headers
        try:
            parsed = urllib.parse.urlsplit(target)
        except ValueError:
            return 400, "application/json; charset=utf-8", b'{"error":"invalid_request_target"}', headers
        if parsed.scheme or parsed.netloc:
            return 400, "application/json; charset=utf-8", b'{"error":"invalid_request_target"}', headers
        route = parsed.path
        hdr_err = _validate_request_headers(route, req_headers)
        if hdr_err is not None:
            return hdr_err[0], "application/json; charset=utf-8", hdr_err[1], headers
        qs = urllib.parse.parse_qs(parsed.query)
        force = qs.get("force", ["0"])[0] in ("1", "true", "yes")
        try:
            if route == "/api/health":
                cached = cache_state["payload"]
                if cached is None:
                    cached = _get_payload(force=False)
                health = {
                    "ok": True,
                    "live": True,
                    "sweep_name": cached.get("sweep_name", ""),
                    "n_runs": len(cached.get("runs") or []),
                    "generated_at": cached.get("generated_at", ""),
                    "poll_interval_s": poll_s,
                }
                return 200, "application/json; charset=utf-8", json.dumps(health).encode("utf-8"), headers
            if route in ("/", "/index.html"):
                headers["Content-Security-Policy"] = csp_hdr
                if str(method).upper() == "HEAD":
                    return 200, "text/html; charset=utf-8", b"", headers
                payload = _get_payload(force=force)
                html_bytes = render_html_string(payload, live_mode=True, poll_interval_s=poll_s).encode("utf-8")
                return 200, "text/html; charset=utf-8", html_bytes, headers
            if route == "/api/data":
                if str(method).upper() == "HEAD":
                    return 200, "application/json; charset=utf-8", b"", headers
                payload = _get_payload(force=force)
                data_bytes = json.dumps(payload, allow_nan=False).encode("utf-8")
                return 200, "application/json; charset=utf-8", data_bytes, headers
            return 404, "application/json; charset=utf-8", b'{"error":"not_found"}', headers
        except Exception as exc:
            err_body = json.dumps({"error": "internal_error", "detail": _mask_secrets(str(exc))[:200]}).encode("utf-8")
            return 500, "application/json; charset=utf-8", err_body, headers

    class _Handler(BaseHTTPRequestHandler):
        def setup(self) -> None:
            super().setup()
            try:
                self.connection.settimeout(10.0)
            except OSError:
                pass

        def log_message(self, format: str, *args: Any) -> None:
            return

        def _handle_any(self, method: str) -> None:
            req_hdrs = list(self.headers.items())
            status, ctype, body, hdrs = _dispatch(method, self.path, req_hdrs)
            try:
                self.send_response(status)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(body)))
                for hk, hv in hdrs.items():
                    self.send_header(hk, hv)
                self.end_headers()
                if method != "HEAD":
                    self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError, TimeoutError, OSError):
                return

        def do_GET(self) -> None:
            self._handle_any("GET")

        def do_HEAD(self) -> None:
            self._handle_any("HEAD")

        def do_POST(self) -> None:
            self._handle_any("POST")

        def do_PUT(self) -> None:
            self._handle_any("PUT")

        def do_DELETE(self) -> None:
            self._handle_any("DELETE")

    srv_cls = _LiveDashboardHTTPServerV6 if ":" in bind_host else _LiveDashboardHTTPServer
    httpd = srv_cls((bind_host, int(port)), _Handler)
    actual_port = int(httpd.server_address[1])
    bound_info["port"] = actual_port
    httpd.dispatch_request = _dispatch  # type: ignore[attr-defined]
    url_host = f"[{bind_host}]" if ":" in bind_host else bind_host
    return httpd, f"http://{url_host}:{actual_port}/"


def serve_live_dashboard(
    *,
    app_dir: str | Path | None = None,
    log_dir: str | Path | None = None,
    title: str | None = None,
    sweep_dirs: list[str | Path] | None = None,
    sweeps_root: str | Path | None = None,
    max_runs: int = 16,
    host: str = "127.0.0.1",
    port: int = 8765,
    poll_interval_s: int = 15,
    open_browser: bool = False,
    cache_ttl_s: float = 2.0,
) -> int:
    """Start the local read-only live dashboard HTTP server and block until Ctrl-C."""
    httpd, url = create_live_server(
        app_dir=app_dir,
        log_dir=log_dir,
        title=title,
        sweep_dirs=sweep_dirs,
        sweeps_root=sweeps_root,
        max_runs=max_runs,
        host=host,
        port=port,
        poll_interval_s=poll_interval_s,
        cache_ttl_s=cache_ttl_s,
    )
    print(f"[LIVE DASHBOARD] Listening on {url} (poll={max(2, int(poll_interval_s))}s, read-only, Ctrl-C to stop)", flush=True)
    if open_browser:
        threading.Timer(0.4, lambda: webbrowser.open(url)).start()
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\n[LIVE DASHBOARD] Shutting down.", flush=True)
    finally:
        httpd.server_close()
    return 0

