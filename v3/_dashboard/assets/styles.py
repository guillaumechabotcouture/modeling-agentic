"""Standalone CSS stylesheet for the calibration & live-debug dashboard."""
from __future__ import annotations

DASHBOARD_CSS = r"""  :root { --bg:#f6f8fb; --card:#fff; --ink:#0f172a; --muted:#64748b; --border:#e2e8f0; --accent:#2563eb; }
  * { box-sizing: border-box; }
  body { margin:0; font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Inter,sans-serif; background:var(--bg); color:var(--ink); line-height:1.45; }
  header { background:linear-gradient(135deg,#0f172a 0%,#1e293b 100%); color:#fff; padding:18px 28px; display:flex; flex-wrap:wrap; align-items:center; justify-content:space-between; gap:14px; border-bottom:3px solid var(--accent); }
  header h1 { margin:0; font-size:20px; font-weight:700; letter-spacing:-0.02em; }
  header .sub { font-size:12.5px; color:#cbd5e1; margin-top:3px; }
  .run-tabs { display:flex; gap:8px; flex-wrap:wrap; }
  .run-tab { background:rgba(255,255,255,0.1); color:#e2e8f0; border:1px solid rgba(255,255,255,0.2); padding:8px 14px; border-radius:8px; cursor:pointer; font-size:13px; font-weight:600; }
  .run-tab.active { background:var(--accent); color:#fff; border-color:var(--accent); }
  main { max-width:1400px; margin:0 auto; padding:20px 24px 48px; }
  .kpi-grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(185px,1fr)); gap:12px; margin-bottom:18px; }
  .kpi { background:var(--card); border:1px solid var(--border); border-radius:10px; padding:13px 15px; }
  .kpi .lbl { font-size:11px; text-transform:uppercase; letter-spacing:0.05em; color:var(--muted); font-weight:600; }
  .kpi .val { font-size:19px; font-weight:700; margin-top:4px; }
  .kpi .meta { font-size:11.5px; color:var(--muted); margin-top:2px; }
  .grid-2 { display:grid; grid-template-columns:1fr 1fr; gap:16px; margin-bottom:18px; }
  @media (max-width:980px) { .grid-2 { grid-template-columns:1fr; } }
  .card { background:var(--card); border:1px solid var(--border); border-radius:12px; padding:16px 18px; margin-bottom:18px; }
  .card h2 { margin:0 0 4px; font-size:15.5px; font-weight:700; display:flex; align-items:center; justify-content:space-between; gap:8px; flex-wrap:wrap; }
  .card .desc { font-size:12.5px; color:var(--muted); margin:0 0 12px; }
  .pill { display:inline-block; padding:2px 8px; border-radius:999px; font-size:11px; font-weight:600; white-space:nowrap; }
  .pill-ok { background:#dcfce7; color:#166534; } .pill-warn { background:#fef3c7; color:#92400e; }
  .pill-bad { background:#fee2e2; color:#991b1b; } .pill-blue { background:#dbeafe; color:#1e40af; }
  .pill-gray { background:#f1f5f9; color:#475569; } .pill-purple { background:#ede9fe; color:#5b21b6; }
  .prov-box { background:#f8fafc; border:1px solid var(--border); border-left:3px solid #7c3aed; border-radius:8px; padding:11px 14px; margin-top:10px; font-size:12px; }
  .prov-box.stale { border-left-color:#dc2626; background:#fef2f2; }
  .prov-box.gap { border-left-color:#d97706; background:#fffbeb; }
  .obs-chip { display:inline-flex; align-items:center; gap:4px; background:#eff6ff; border:1px solid #bfdbfe; color:#1e40af; border-radius:6px; padding:2px 7px; font-size:11px; font-weight:600; cursor:pointer; margin:2px 4px 2px 0; }
  .obs-chip:hover { background:#dbeafe; border-color:#2563eb; }
  .obs-chip.stale { background:#fee2e2; border-color:#fca5a5; color:#991b1b; }
  .obs-chip.excl { background:#f1f5f9; border-color:#cbd5e1; color:#475569; cursor:default; }
  .controls { display:flex; flex-wrap:wrap; gap:10px 14px; align-items:center; margin-bottom:12px; padding:10px 12px; background:#f8fafc; border:1px solid var(--border); border-radius:8px; font-size:12.5px; }
  .controls label { display:inline-flex; align-items:center; gap:5px; font-weight:600; color:#334155; }
  .controls select { padding:4px 8px; border-radius:6px; border:1px solid #cbd5e1; background:#fff; font-size:12.5px; }
  table { width:100%; border-collapse:collapse; font-size:12.5px; }
  th, td { text-align:left; padding:7px 9px; border-bottom:1px solid var(--border); vertical-align:top; }
  th { background:#f8fafc; font-weight:600; color:#334155; font-size:11px; text-transform:uppercase; letter-spacing:0.03em; }
  tr.clickable { cursor:pointer; } tr.selected td { background:#eff6ff !important; }
  .num { text-align:right; font-variant-numeric:tabular-nums; }
  .bar-stack { display:flex; height:25px; border-radius:7px; overflow:hidden; background:#e2e8f0; margin:6px 0 8px; }
  .bar-seg { display:flex; align-items:center; justify-content:center; color:#fff; font-size:11px; font-weight:700; white-space:nowrap; overflow:hidden; padding:0 6px; }
  .legend { display:flex; flex-wrap:wrap; gap:12px; font-size:12px; color:#334155; margin:6px 0 10px; }
  .legend-item { display:inline-flex; align-items:center; gap:5px; }
  .swatch { width:11px; height:11px; border-radius:3px; display:inline-block; }
  .svg-wrap { position:relative; width:100%; overflow-x:auto; }
  .tooltip { position:fixed; pointer-events:none; background:rgba(15,23,42,0.95); color:#fff; padding:8px 10px; border-radius:7px; font-size:12px; line-height:1.4; box-shadow:0 4px 12px rgba(0,0,0,0.25); z-index:9999; display:none; max-width:300px; }
  .note-box { background:#eff6ff; border-left:3px solid var(--accent); padding:9px 12px; border-radius:6px; font-size:12.5px; color:#1e3a8a; margin-top:10px; }
  .stage-bar-row { display:grid; grid-template-columns:230px 1fr 125px; gap:10px; align-items:center; margin-bottom:6px; font-size:12px; }
  .stage-track { background:#f1f5f9; height:18px; border-radius:4px; overflow:hidden; }
  .stage-fill { height:100%; border-radius:4px; }
  .scroll-tbl { max-height:360px; overflow-y:auto; border:1px solid var(--border); border-radius:8px; }
  .small-grid { display:grid; grid-template-columns:repeat(auto-fill,minmax(275px,1fr)); gap:12px; margin-bottom:14px; }
  .mini-card { border:1px solid var(--border); border-radius:9px; padding:10px 11px; background:#fcfdff; cursor:pointer; }
  .mini-card:hover { border-color:var(--accent); } .mini-card.selected { border-color:var(--accent); background:#eff6ff; }
  .mini-hdr { display:flex; justify-content:space-between; align-items:baseline; font-size:12px; font-weight:700; margin-bottom:4px; gap:6px; }
  .mini-sub { font-size:11px; color:var(--muted); font-weight:500; }
  .subtabs { display:flex; gap:8px; margin-bottom:16px; border-bottom:2px solid var(--border); padding-bottom:8px; }
  .subtab { background:#fff; border:1px solid var(--border); color:#334155; padding:7px 14px; border-radius:8px; font-size:13px; font-weight:600; cursor:pointer; }
  .subtab.active { background:#0f172a; color:#fff; border-color:#0f172a; }
  .search-inp { padding:5px 10px; border:1px solid #cbd5e1; border-radius:6px; font-size:12.5px; min-width:230px; }
  .col-chip { display:inline-block; background:#f1f5f9; color:#334155; font-family:ui-monospace,SFMono-Regular,Menlo,monospace; font-size:10.5px; padding:1px 5px; border-radius:4px; margin:1px 2px 1px 0; }
  a.src-link { color:var(--accent); text-decoration:none; word-break:break-all; font-size:11.5px; }
  a.src-link:hover { text-decoration:underline; }
  pre.forensics { background:#0f172a; color:#e2e8f0; padding:14px; border-radius:8px; font-size:11.5px; overflow-x:auto; max-height:420px; white-space:pre-wrap; }
  .live-bar { display:none; align-items:center; gap:8px; flex-wrap:wrap; background:rgba(255,255,255,0.08); border:1px solid rgba(255,255,255,0.18); padding:6px 10px; border-radius:8px; font-size:12px; color:#e2e8f0; }
  .live-bar.visible { display:flex; }
  .live-dot { width:9px; height:9px; border-radius:50%; background:#22c55e; display:inline-block; box-shadow:0 0 0 0 rgba(34,197,94,0.7); animation:livePulse 1.8s infinite; }
  .live-dot.paused { background:#f59e0b; animation:none; }
  .live-dot.err { background:#ef4444; animation:none; }
  @keyframes livePulse { 0%{box-shadow:0 0 0 0 rgba(34,197,94,0.7)} 70%{box-shadow:0 0 0 7px rgba(34,197,94,0)} 100%{box-shadow:0 0 0 0 rgba(34,197,94,0)} }
  .live-btn { background:rgba(255,255,255,0.14); color:#fff; border:1px solid rgba(255,255,255,0.22); border-radius:6px; padding:3px 9px; font-size:11.5px; font-weight:600; cursor:pointer; }
  .live-btn:hover { background:rgba(255,255,255,0.24); }
  .live-sel { background:#0f172a; color:#fff; border:1px solid rgba(255,255,255,0.25); border-radius:6px; padding:2px 6px; font-size:11.5px; }
  .console-tail { background:#0f172a; color:#e2e8f0; border-radius:8px; padding:10px 12px; font-family:ui-monospace,SFMono-Regular,Menlo,monospace; font-size:11.5px; max-height:380px; overflow-y:auto; }
  .ev-row { display:flex; gap:8px; align-items:flex-start; padding:3px 0; border-bottom:1px solid rgba(148,163,184,0.12); word-break:break-word; }
  .ev-tag { flex:0 0 auto; font-size:10px; font-weight:700; padding:1px 6px; border-radius:4px; background:#334155; color:#e2e8f0; min-width:50px; text-align:center; }
  .ev-tag.TOOL, .ev-tag.CMD { background:#1d4ed8; color:#dbeafe; }
  .ev-tag.CALIB { background:#0f766e; color:#ccfbf1; }
  .ev-tag.WARN { background:#991b1b; color:#fee2e2; }
  .ev-tag.RESULT, .ev-tag.DONE { background:#166534; color:#dcfce7; }
  .ev-tag.MSG { background:#6d28d9; color:#ede9fe; }
  .metric-chips { display:flex; flex-wrap:wrap; gap:6px; margin:8px 0 10px; }
  .metric-chip { background:#f8fafc; border:1px solid var(--border); border-radius:6px; padding:4px 8px; font-size:11.5px; }
  .fail-list { margin:8px 0 0; padding-left:18px; font-size:12px; color:#991b1b; }
  .fail-list li { margin-bottom:4px; }
  .warn-list { margin:8px 0 0; padding-left:18px; font-size:12px; color:#92400e; }
  .warn-list li { margin-bottom:4px; }
  .subtabs { display:flex; gap:7px; flex-wrap:wrap; margin-bottom:16px; border-bottom:2px solid var(--border); padding-bottom:8px; }
  .mode-pills { display:inline-flex; gap:4px; background:#e2e8f0; padding:3px; border-radius:7px; }
  .mode-pill { border:none; background:transparent; color:#334155; padding:4px 10px; border-radius:5px; font-size:12px; font-weight:600; cursor:pointer; }
  .mode-pill.active { background:#fff; color:#0f172a; box-shadow:0 1px 2px rgba(15,23,42,0.12); }
  .dl-btn { background:#fff; color:#334155; border:1px solid #cbd5e1; border-radius:6px; padding:4px 9px; font-size:11.5px; font-weight:600; cursor:pointer; }
  .dl-btn:hover { border-color:var(--accent); color:var(--accent); }
  .diag-bad { color:#b91c1c; font-weight:700; }
  .diag-warn { color:#b45309; font-weight:700; }
  .diag-muted { color:#64748b; }
  .warn-banner { background:#fef3c7; border:1px solid #f59e0b; color:#92400e; padding:10px 14px; border-radius:8px; font-size:12.5px; margin-bottom:14px; }
  .code-shell { background:#0f172a; color:#e2e8f0; border-radius:8px; overflow:auto; max-height:620px; font-family:ui-monospace,SFMono-Regular,Menlo,monospace; font-size:12px; line-height:1.48; }
  .code-tbl { width:100%; border-collapse:collapse; font-family:inherit; font-size:inherit; }
  .code-tbl td { border:none; padding:1px 10px; vertical-align:top; white-space:pre; }
  .code-ln { width:48px; text-align:right; color:#64748b; user-select:none; border-right:1px solid rgba(148,163,184,0.2) !important; }
  .file-pills { display:flex; flex-wrap:wrap; gap:6px; margin-bottom:12px; }
  .file-pill { background:#f8fafc; border:1px solid var(--border); color:#334155; padding:5px 10px; border-radius:7px; font-size:12px; font-weight:600; cursor:pointer; font-family:ui-monospace,SFMono-Regular,Menlo,monospace; }
  .file-pill.active { background:#0f172a; color:#fff; border-color:#0f172a; }
  .param-chips { display:flex; flex-wrap:wrap; gap:6px; margin:8px 0 10px; }
  .param-chip { display:inline-flex; align-items:center; gap:5px; background:#f8fafc; border:1px solid var(--border); padding:4px 8px; border-radius:6px; font-size:11.5px; cursor:pointer; font-family:ui-monospace,SFMono-Regular,Menlo,monospace; }
  .param-chip.checked { background:#eff6ff; border-color:#2563eb; color:#1e40af; font-weight:600; }
  .role-bar { display:flex; flex-wrap:wrap; gap:8px; margin-bottom:10px; }"""
