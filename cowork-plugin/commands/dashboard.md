---
description: "Build or refresh the self-contained zero-CDN Interactive HTML5 Modeling Workbench (output/interactive_dashboard.html) and surface it in Claude Desktop."
argument-hint: "[optional: workspace path (defaults to current directory)]"
---

# Interactive Modeling Workbench & Figure Visualizer

Generate a fresh, zero-external-dependency HTML5 + inline SVG/JS dashboard from the current workspace artifacts so the user can visually inspect calibration fits, residuals, prior-to-posterior contraction, live WTP/budget/H1-H2 decision-flip sliders, verification checks, and all high-DPI PNG figures right inside Claude Desktop.

## Execution Steps
1. Determine target workspace directory (`$ARGUMENTS` if provided, else `.`).
2. Run:
   - **If host MCP tool `build_interactive_dashboard` is available:** call `build_interactive_dashboard(workspace_dir=...)`.
   - **Otherwise:** run `python3 <plugin_scripts>/build_dashboard.py --workspace <dir> --out <dir>/output/interactive_dashboard.html`.
3. Verify `output/interactive_dashboard.html` was written cleanly and report its 4 populated tabs + number of embedded PNG figures, calibration streams, and policy scenarios.
4. Surface `output/interactive_dashboard.html` directly to the user (as an interactive Artifact / side-panel preview in Claude Desktop Cowork, and provide its exact file path for opening in any browser).
