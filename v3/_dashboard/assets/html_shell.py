"""Standalone HTML shell for the calibration & live-debug dashboard."""
from __future__ import annotations

DASHBOARD_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Calibration, Model Evolution &amp; Weighting Dashboard</title>
<style>
/*__DASHBOARD_CSS__*/
</style>
</head>
<body>
<header>
  <div>
    <h1>Calibration, Model Evolution &amp; Diagnostics Microscope</h1>
    <div class="sub" id="header-sub">Loading...</div>
  </div>
  <div style="display:flex;align-items:center;gap:10px;flex-wrap:wrap">
    <div class="live-bar" id="live-bar">
      <span class="live-dot" id="live-dot"></span>
      <b id="live-label">LIVE</b>
      <button class="live-btn" id="live-toggle">Pause</button>
      <button class="live-btn" id="live-refresh">Refresh</button>
      <select class="live-sel" id="live-interval" title="Auto-refresh interval">
        <option value="5000">5s</option>
        <option value="15000">15s</option>
        <option value="30000">30s</option>
        <option value="60000">60s</option>
      </select>
      <span id="live-updated" style="color:#cbd5e1;font-size:11.5px"></span>
    </div>
    <button class="live-btn" id="copy-link-btn" title="Copy deep link to current run &amp; tab">Copy Link</button>
    <div class="run-tabs" id="run-tabs"></div>
  </div>
</header>
<main id="app"></main>
<div class="tooltip" id="tooltip"></div>
<script>
/*__DASHBOARD_JS__*/
</script>
</body>
</html>
"""
