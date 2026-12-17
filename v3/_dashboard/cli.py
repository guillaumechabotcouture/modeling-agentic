"""Command-line entry point for rendering, serving, and packing calibration dashboards."""
from __future__ import annotations

import argparse
from pathlib import Path

from v3._dashboard.bundle import pack_run_bundle
from v3._dashboard.render import (
    _write_html,
    build_dashboard_payload,
    render_calibration_dashboard,
)
from v3._dashboard.server import serve_live_dashboard

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Render, live-serve, or bundle the interactive calibration & debug dashboard.")
    ap.add_argument("--app-dir", type=Path, default=None, help="Single workspace app_dir")
    ap.add_argument("--log-dir", type=Path, default=None, help="Optional v3_logs directory for single workspace")
    ap.add_argument("--title", default=None, help="Optional dashboard title override")
    ap.add_argument(
        "--sweep-dir",
        type=Path,
        action="append",
        default=[],
        help="Multi-run sweep directory containing vm_jobs/ or a single job bundle (repeatable)",
    )
    ap.add_argument(
        "--sweeps-root",
        type=Path,
        default=None,
        help="Root directory containing multiple Coiled sweep folders (auto-discovers active/recent runs)",
    )
    ap.add_argument("--max-runs", type=int, default=None, help="Maximum runs to display (default: 16 for --serve/--sweeps-root, unlimited for static/pack)")
    ap.add_argument("--out", type=Path, default=None, help="Output HTML path (static offline mode)")
    ap.add_argument("--pack-bundle", type=Path, default=None, help="Export a clean, secret-free shareable .zip bundle at this path")
    ap.add_argument("--include-media", action="store_true", help="With --pack-bundle: also include PDFs/XMLs in data_collected/ (larger zip)")
    ap.add_argument("--serve", action="store_true", help="Run a local read-only live HTTP server with auto-refresh")
    ap.add_argument("--host", default="127.0.0.1", help="Loopback bind host for --serve (default: 127.0.0.1)")
    ap.add_argument("--port", type=int, default=8765, help="Port for --serve (default: 8765)")
    ap.add_argument("--interval", type=int, default=15, help="Auto-refresh interval in seconds for --serve (default: 15)")
    ap.add_argument("--open", dest="open_browser", action="store_true", help="Open the live dashboard URL in the default browser")
    args = ap.parse_args(argv)

    has_sweeps = bool(args.sweep_dir) or (args.sweeps_root is not None)
    if not has_sweeps and args.app_dir is None:
        ap.error("Provide --app-dir, --sweep-dir, or --sweeps-root")

    eff_max_runs = args.max_runs if args.max_runs is not None else (16 if (args.serve or args.sweeps_root is not None) else 0)
    if args.pack_bundle is not None:
        zip_path, man = pack_run_bundle(
            args.pack_bundle,
            app_dir=args.app_dir,
            log_dir=args.log_dir,
            title=args.title,
            sweep_dirs=args.sweep_dir or None,
            sweeps_root=args.sweeps_root,
            max_runs=eff_max_runs,
            include_media=bool(args.include_media),
        )
        mb = round(zip_path.stat().st_size / (1024 * 1024), 2)
        print(f"PACKED {zip_path} ({mb} MB, {len(man['runs'])} run(s), {man['total_files']} files)")
        return 0

    if args.serve:
        return serve_live_dashboard(
            app_dir=args.app_dir,
            log_dir=args.log_dir,
            title=args.title,
            sweep_dirs=args.sweep_dir or None,
            sweeps_root=args.sweeps_root,
            max_runs=eff_max_runs,
            host=args.host,
            port=args.port,
            poll_interval_s=args.interval,
            open_browser=args.open_browser,
        )

    if has_sweeps:
        if args.out is not None:
            out = args.out
        elif len(args.sweep_dir) == 1:
            out = args.sweep_dir[0] / "calibration_dashboard.html"
        elif args.sweeps_root is not None:
            out = args.sweeps_root / "calibration_dashboard.html"
        else:
            out = Path("calibration_dashboard.html")
        payload = build_dashboard_payload(
            sweep_dirs=args.sweep_dir or None,
            sweeps_root=args.sweeps_root,
            title=args.title,
            max_runs=eff_max_runs,
        )
        res = _write_html(payload, out)
    else:
        res = render_calibration_dashboard(args.app_dir, log_dir=args.log_dir, out_path=args.out, title=args.title)
    print(f"WROTE {res} ({round(res.stat().st_size / 1024, 1)} KB)")
    return 0

