"""Architectural, single-source-of-truth, packaging, and standalone JS tests for v4.5.5."""
from __future__ import annotations

import ast
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_v455_single_source_of_truth_contract_binding() -> None:
    """Seal, fit_contract, verifier, and dashboard all bind to `v3._contract_utils` (zero duplicate drift)."""
    import v3._contract_utils as cu
    import v3._dashboard.common as dc
    import v3._verifier.calibration as vc
    import v3.holdout_seal as hs
    import v3.lib.fit_contract as fc

    assert fc._row_ci_get is cu.row_ci_get
    assert dc._row_ci_get is cu.row_ci_get
    assert vc._row_ci_get is cu.row_ci_get
    assert hs._fit_row_ci is cu.row_ci_str_lower
    assert hs._is_holdout_fit_split is cu.is_holdout_fit_split
    assert fc._is_allowed_preholdout_split is cu.is_allowed_preholdout_split
    assert dc._is_allowed_preholdout_split is cu.is_allowed_preholdout_split
    assert fc._confine_file is cu.confine_regular_file
    assert dc._confine_regular_file is cu.confine_regular_file

    # Verify alias precedence consistency on capitalized `Modeled` + lowercase `predicted`
    sample = {"Modeled": "200", "predicted": "100", "Scoring_Role": "diagnostic_only"}
    assert cu.row_ci_get(sample, cu.FIT_CSV_ALIASES["modeled"]) == "200"
    assert cu.row_ci_str_lower(sample, cu.FIT_CSV_ALIASES["modeled"]) == "200"
    assert cu.row_ci_get(sample, cu.FIT_CSV_ALIASES["scoring_role"]) == "diagnostic_only"


def test_v455_standalone_dashboard_assets_and_node_js_unit_tests(tmp_path: Path) -> None:
    """Standalone `dashboard.{html,css,js}` assemble cleanly and `dashboard.js` passes `node --check` + JS unit tests."""
    from v3.calibration_dashboard import render_html_string

    assets_dir = ROOT / "v3" / "_dashboard" / "assets"
    html_p = assets_dir / "dashboard.html"
    css_p = assets_dir / "dashboard.css"
    js_p = assets_dir / "dashboard.js"
    assert html_p.is_file() and css_p.is_file() and js_p.is_file()

    # Offline single-file assembly leaves zero unresolved placeholders
    rendered = render_html_string({"generated_at": "2026-12-17", "runs": []}, live_mode=False, poll_interval_s=15)
    for token in ("/*__DASHBOARD_CSS__*/", "/*__DASHBOARD_JS__*/", "__LIVE_MODE__", "__POLL_MS__", "__PAYLOAD_JSON__"):
        assert token not in rendered, f"Unresolved template token in rendered HTML: {token}"
    assert "<style>" in rendered and "<script>" in rendered

    node_bin = shutil.which("node")
    if not node_bin:
        pytest.skip("node not installed on PATH")

    # 1. Native `node --check` directly on standalone v3/_dashboard/assets/dashboard.js (no HTML regex scraping!)
    chk = subprocess.run([node_bin, "--check", str(js_p)], capture_output=True, text=True)
    assert chk.returncode == 0, f"dashboard.js syntax check failed:\n{chk.stderr}"

    # 2. Direct Node execution of standalone dashboard.js testing calendar axis, gap preservation, WAPE banner & provenance
    js_src = (
        js_p.read_text(encoding="utf-8")
        .replace("__LIVE_MODE__", "false")
        .replace("__POLL_MS__", "15000")
        .replace("__PAYLOAD_JSON__", json.dumps({"generated_at": "2026-12-17", "runs": []}))
    )
    harness = f"""
const _noop = () => ({{
  innerHTML: "", textContent: "", style: {{}}, value: "", options: [], classList: {{ add(){{}}, remove(){{}} }},
  addEventListener(){{}}, querySelector(){{ return null; }}, querySelectorAll(){{ return []; }}, appendChild(){{}},
}});
global.document = {{ getElementById: _noop, querySelectorAll: () => [], createElement: _noop, body: _noop, hidden: false, addEventListener(){{}} }};
global.window = {{ location: {{ search: "", protocol: "file:", href: "file:///x.html" }}, history: {{}}, addEventListener(){{}} }};
{js_src}
const ax = buildCalendarAxis([
  {{ period: "2020-01-01", is_calendar: true, t_start: 2020.0, t_end: 2020.0, t_mid: 2020.0 }},
  {{ period: "2020-06-01", is_calendar: true, t_start: 2020 + 152/366, t_end: 2020 + 152/366, t_mid: 2020 + 152/366 }},
], 60, 800);
if (!ax.ticks.length || ax.ticks[0].lbl !== "2020-01") {{
  throw new Error("Unexpected calendar axis ticks: " + JSON.stringify(ax.ticks));
}}
const banner = renderWapeAuditBanner({{
  wape_scoring_audit: {{
    train: {{
      overall_wape: 0.12, n_scored_rows: 10, n_excluded_rows: 2, n_groups: 2,
      aggregation_rule: "equal_group_mean",
      groups: {{ "count:cases": {{ wape: 0.10, n_rows: 5 }}, "proportion": {{ wape: 0.14, n_rows: 5 }} }},
      comparability_warnings: [],
    }}
  }}
}});
if (!banner.includes("count:cases") || !banner.includes("proportion")) {{
  throw new Error("WAPE banner missing group keys: " + banner);
}}
console.log("STANDALONE_JS_OK");
"""
    runner = tmp_path / "test_dashboard_standalone.js"
    runner.write_text(harness, encoding="utf-8")
    res = subprocess.run([node_bin, str(runner)], capture_output=True, text=True)
    assert res.returncode == 0, res.stderr + res.stdout
    assert "STANDALONE_JS_OK" in res.stdout


def test_v455_harbor_and_cowork_packaging_includes_modular_files_and_assets(tmp_path: Path) -> None:
    """Both Harbor package discovery and Cowork plugin build ship `_contract_utils`, `_fit/`, and `_dashboard/assets/`."""
    from scripts import build_cowork_plugin
    from v3 import harbor_agent

    rels = {rel for _, rel in harbor_agent.collect_v3_package_files()}
    for req in (
        "v3/_contract_utils.py",
        "v3/calibration_dashboard.py",
        "v3/_dashboard/common.py",
        "v3/_dashboard/fit_extract.py",
        "v3/_dashboard/render.py",
        "v3/_dashboard/bundle.py",
        "v3/_dashboard/assets/dashboard.html",
        "v3/_dashboard/assets/dashboard.css",
        "v3/_dashboard/assets/dashboard.js",
        "v3/lib/fit_contract.py",
        "v3/lib/_fit/calendar.py",
        "v3/lib/_fit/wape.py",
        "v3/lib/_fit/diagnostics.py",
        "v3/lib/_fit/provenance.py",
    ):
        assert req in rels, f"Missing {req} from harbor_agent.collect_v3_package_files()"

    # Cowork plugin build cleanly imports v3.verifier, v3.holdout_seal, and v3.lib.fit_contract standalone
    dist = tmp_path / "cowork_dist"
    build_cowork_plugin.build_plugin(out_dir=dist, include_mcp_bridge=False)
    scripts_dir = dist / "plugins" / "modeling-agentic" / "skills" / "policy-modeling" / "scripts"
    assert (scripts_dir / "v3" / "_contract_utils.py").is_file()
    assert (scripts_dir / "v3" / "lib" / "_fit" / "wape.py").is_file()
    env = {**os.environ, "PYTHONPATH": str(scripts_dir)}
    chk = subprocess.run(
        [sys.executable, "-c", "import v3.verifier, v3.holdout_seal, v3.lib.fit_contract; print('COWORK_IMPORT_OK')"],
        cwd=str(tmp_path),
        env=env,
        capture_output=True,
        text=True,
    )
    assert chk.returncode == 0, chk.stderr + chk.stdout
    assert "COWORK_IMPORT_OK" in chk.stdout


def test_v455_modularity_bounds_py310_ast_and_version_sync() -> None:
    """Guardrail against regressing back to monoliths, Python 3.11+ syntax, or version drift."""
    import v3

    assert v3.__version__ == "4.5.5"
    plugin = json.loads((ROOT / "cowork-plugin" / ".claude-plugin" / "plugin.json").read_text(encoding="utf-8"))
    assert plugin["version"] == v3.__version__

    # Modularity bounds on refactored entrypoints & submodules
    assert len((ROOT / "v3" / "calibration_dashboard.py").read_text(encoding="utf-8").splitlines()) <= 200
    assert len((ROOT / "v3" / "lib" / "fit_contract.py").read_text(encoding="utf-8").splitlines()) <= 120
    for sub_dir in (ROOT / "v3" / "_dashboard", ROOT / "v3" / "lib" / "_fit"):
        for pyf in sorted(sub_dir.glob("*.py")):
            n_loc = len(pyf.read_text(encoding="utf-8").splitlines())
            assert n_loc <= 1200, f"{pyf.relative_to(ROOT)} grew to {n_loc} lines (>1200)"

    # Python 3.10 AST across all v3/ and cloud/ modules + zero domain literals across v3/ and cowork-plugin/
    forbidden_re = re.compile(
        r"\b(?:polio|measles|covid|sars-cov|tuberculosis|malaria|hiv|hpv|ebola|cholera|"
        r"pakistan|afghanistan|england|wales|colombia|india|nigeria)\b",
        re.I,
    )
    for root_name in ("v3", "cloud"):
        for pyf in sorted((ROOT / root_name).rglob("*.py")):
            ast.parse(pyf.read_text(encoding="utf-8"), filename=str(pyf.relative_to(ROOT)), feature_version=(3, 10))
    for root_name in ("v3", "cowork-plugin"):
        for fp in sorted((ROOT / root_name).rglob("*")):
            if fp.is_file() and fp.suffix in (".py", ".html", ".css", ".js", ".md", ".json", ".yaml", ".yml"):
                hits = forbidden_re.findall(fp.read_text(encoding="utf-8", errors="replace"))
                assert not hits, f"Domain literal in {fp.relative_to(ROOT)}: {hits[:5]}"
