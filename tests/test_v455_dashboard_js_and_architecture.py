"""Architectural, single-source-of-truth, packaging, standalone JS, and Codex regression tests for v4.5.5."""
from __future__ import annotations

import ast
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from unittest import mock

import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_v455_single_source_of_truth_contract_binding() -> None:
    """Seal, fit_contract, verifier, and dashboard all bind to `v3._contract_utils` (zero duplicate drift)."""
    import v3._contract_utils as cu
    import v3._dashboard.common as dc
    import v3._verifier.calibration as vc
    import v3.calibration_dashboard as cd
    import v3.holdout_seal as hs
    import v3.lib.fit_contract as fc

    assert fc._row_ci_get is cu.row_ci_get
    assert dc._row_ci_get is cu.row_ci_get
    assert vc._row_ci_get is cu.row_ci_get
    assert hs._fit_row_ci is cu.row_ci_str_lower
    assert hs._is_holdout_fit_split is cu.is_holdout_fit_split
    assert fc._is_holdout_fit_split is cu.is_holdout_fit_split
    assert cd._is_holdout_fit_split is cu.is_holdout_fit_split
    assert fc._is_allowed_preholdout_split is cu.is_allowed_preholdout_split
    assert dc._is_allowed_preholdout_split is cu.is_allowed_preholdout_split
    assert fc._confine_file is cu.confine_regular_file
    assert dc._confine_regular_file is cu.confine_regular_file

    # Backward-compatible facade re-exports & keyword argument names
    assert cd.parse_calendar_bounds is fc.parse_calendar_bounds
    assert cd.compute_group_aware_wape is fc.compute_group_aware_wape
    sample = {"Modeled": "200", "predicted": "100", "Scoring_Role": "diagnostic_only"}
    assert cd._row_ci_get(row=sample, names=cu.FIT_CSV_ALIASES["modeled"]) == "200"
    assert cu.row_ci_str_lower(sample, cu.FIT_CSV_ALIASES["modeled"]) == "200"
    long_url = "https://example.org/" + ("a" * 520)
    assert cd._safe_http_url(url=long_url) == long_url
    assert cu.safe_http_url(url=long_url, max_len=500) == ""


def test_v455_pure_python_dashboard_assets_wheel_portability_and_node_js(tmp_path: Path) -> None:
    """Pure-Python asset modules work in `.py`-only wheels (Coiled/Harbor) and pass `node --check` + JS unit tests."""
    from v3._dashboard.assets import DASHBOARD_CSS, DASHBOARD_HTML, DASHBOARD_JS
    from v3.calibration_dashboard import render_html_string

    assert "/*__DASHBOARD_CSS__*/" in DASHBOARD_HTML
    assert "/*__DASHBOARD_JS__*/" in DASHBOARD_HTML
    assert len(DASHBOARD_CSS) > 1000 and len(DASHBOARD_JS) > 10000

    # Offline single-file assembly leaves zero unresolved placeholders
    rendered = render_html_string({"generated_at": "2026-12-17", "runs": []}, live_mode=False, poll_interval_s=15)
    for token in ("/*__DASHBOARD_CSS__*/", "/*__DASHBOARD_JS__*/", "__LIVE_MODE__", "__POLL_MS__", "__PAYLOAD_JSON__"):
        assert token not in rendered, f"Unresolved template token in rendered HTML: {token}"
    assert "<style>" in rendered and "<script>" in rendered

    # Simulate a pure-.py-only Coiled package_sync wheel (copying ONLY *.py under v3/) and render in isolation
    wheel_root = tmp_path / "py_only_wheel"
    for pyf in (ROOT / "v3").rglob("*.py"):
        if "__pycache__" in pyf.parts or pyf.is_symlink():
            continue
        dst = wheel_root / pyf.relative_to(ROOT)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(pyf, dst)
    env = {**os.environ, "PYTHONPATH": str(wheel_root)}
    chk_whl = subprocess.run(
        [sys.executable, "-c", "from v3.calibration_dashboard import render_html_string; h = render_html_string({'runs': []}); assert '<script>' in h and '__PAYLOAD_JSON__' not in h; print('PY_ONLY_WHEEL_OK')"],
        cwd=str(tmp_path),
        env=env,
        capture_output=True,
        text=True,
    )
    assert chk_whl.returncode == 0, chk_whl.stderr + chk_whl.stdout
    assert "PY_ONLY_WHEEL_OK" in chk_whl.stdout

    node_bin = shutil.which("node")
    if not node_bin:
        pytest.skip("node not installed on PATH")

    # 1. Native `node --check` on DASHBOARD_JS directly
    js_out = tmp_path / "dashboard.js"
    js_out.write_text(DASHBOARD_JS + "\n", encoding="utf-8")
    chk = subprocess.run([node_bin, "--check", str(js_out)], capture_output=True, text=True)
    assert chk.returncode == 0, f"DASHBOARD_JS syntax check failed:\n{chk.stderr}"

    # 2. Direct Node execution testing calendar axis & WAPE audit banner
    js_src = (
        DASHBOARD_JS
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


def test_v455_codex_review_regressions(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Direct regression coverage for all P0/P1/P2 findings caught by Codex on PR #550."""
    import v3.calibration_dashboard as cd
    import v3.lib.fit_contract as fc
    from v3._dashboard.common import _clean_metric_scalar

    # 1. P0 Backslash path normalization cannot bypass sealed CSV preview filtering
    app_bs = tmp_path / "app_bs"
    (app_bs / "data_collected" / "holdout").mkdir(parents=True)
    (app_bs / "output").mkdir(parents=True)
    (app_bs / "data_collected" / "holdout" / "obs_train.csv").write_text("year,cases\n2025,777888\n", encoding="utf-8")
    (app_bs / "data_collected" / "manifest.json").write_text(
        json.dumps({"datasets": [{"filename": "holdout\\obs_train.csv", "source": "Test"}]}),
        encoding="utf-8",
    )
    (app_bs / "output" / "calibration.json").write_text(json.dumps({"ess": 400}), encoding="utf-8")
    log_bs = tmp_path / "logs_bs"
    log_bs.mkdir()
    (log_bs / "holdout_seal_ledger.json").write_text(
        json.dumps({"configured": True, "currently_sealed": True, "seal_status": "sealed", "holdout_looks": 0}),
        encoding="utf-8",
    )
    pay_bs = cd.extract_workspace_payload(app_bs, log_dir=log_bs)
    assert pay_bs["data_inventory"]["files"][0]["preview_rows"] == []
    assert "777888" not in json.dumps(pay_bs)

    # 2. P1 + P2 _clean_metric_scalar: mask BEFORE truncating + preserve exact int & 4-decimal float precision
    cred = ("x" * 138) + " https://user:DemoPass@example.org"
    cleaned_cred = _clean_metric_scalar(cred)
    assert "DemoPass" not in str(cleaned_cred)
    assert len(str(cleaned_cred)) <= 120
    assert _clean_metric_scalar(0.01234567) == 0.0123
    assert _clean_metric_scalar(123456) == 123456 and isinstance(_clean_metric_scalar(123456), int)

    # 3. P1 Relative workspace path preserves scientific_rigor declarations from decision_contract.yaml
    rel_root = tmp_path / "rel_case"
    app_rel = rel_root / "app"
    (app_rel / "output").mkdir(parents=True)
    (app_rel / "decision_contract.yaml").write_text(
        "physical_ordering_constraints:\n  - 'a < b'\nuncertain_parameters:\n  - alpha\n",
        encoding="utf-8",
    )
    (app_rel / "output" / "calibration.json").write_text(json.dumps({"ess": 400}), encoding="utf-8")
    monkeypatch.chdir(rel_root)
    pay_rel = cd.build_dashboard_payload(app_dir="app")
    sr = pay_rel["runs"][0]["scientific_rigor"]
    assert sr["parameter_ordering"]["declared_constraints"] == ["a < b"]
    assert any(d.get("name") == "alpha" for d in sr["contracted_sweeps"]["declared"])

    # 4. P2 Facade monkeypatching works across both calibration_dashboard and fit_contract
    with mock.patch.object(cd, "extract_workspace_payload", return_value={"job_id": "mocked"}) as m_ext:
        out_p = cd.build_dashboard_payload(app_dir=app_rel)
        assert m_ext.call_count == 1
        assert out_p["runs"] == [{"job_id": "mocked"}]

    target_diag = tmp_path / "never_written.csv"
    with mock.patch.object(fc, "_atomic_write_text") as m_wr:
        fc.write_diagnostic_timeseries(
            target_diag,
            [{"stream_id": "s1", "split": "train", "metric": "cases", "stratum": "all", "period": "2020", "observed": 10, "modeled": 10}],
        )
        assert m_wr.call_count == 1
        assert not target_diag.exists()

    with mock.patch.object(fc, "load_stream_metadata", return_value={"train|cases|all": {"units": "cases"}}) as m_meta:
        _, _, sm = fc.load_diagnostic_timeseries(app_rel, allow_holdout=True)
        assert m_meta.call_count == 1
        assert "train|cases|all" in sm


def test_v455_harbor_and_cowork_packaging_includes_modular_files(tmp_path: Path) -> None:
    """Harbor discovers all modular `.py` files (including pure-Python dashboard assets, excluding stray `.html`); Cowork bundles verifier + `_contract_utils` + `_fit` + `_proc`."""
    from scripts import build_cowork_plugin
    from v3 import harbor_agent

    rels = {rel for _, rel in harbor_agent.collect_v3_package_files()}
    assert all(r.endswith(".py") for r in rels), "Harbor package collector must only ship .py modules"
    for req in (
        "v3/_contract_utils.py",
        "v3/calibration_dashboard.py",
        "v3/_dashboard/common.py",
        "v3/_dashboard/fit_extract.py",
        "v3/_dashboard/render.py",
        "v3/_dashboard/bundle.py",
        "v3/_dashboard/assets/__init__.py",
        "v3/_dashboard/assets/html_shell.py",
        "v3/_dashboard/assets/styles.py",
        "v3/_dashboard/assets/app_js.py",
        "v3/lib/fit_contract.py",
        "v3/lib/_fit/calendar.py",
        "v3/lib/_fit/wape.py",
        "v3/lib/_fit/diagnostics.py",
        "v3/lib/_fit/provenance.py",
    ):
        assert req in rels, f"Missing {req} from harbor_agent.collect_v3_package_files()"

    # Verify untracked .html files under a fake pkg_dir are NOT collected by Harbor
    fake_pkg = tmp_path / "repo" / "v3"
    (fake_pkg / "runs" / "output").mkdir(parents=True)
    (fake_pkg / "__init__.py").write_text("", encoding="utf-8")
    (fake_pkg / "runs" / "output" / "calibration_dashboard.html").write_text("SECRET", encoding="utf-8")
    fake_rels = {rel for _, rel in harbor_agent.collect_v3_package_files(fake_pkg)}
    assert fake_rels == {"v3/__init__.py"}

    # Cowork plugin build cleanly imports v3.verifier, v3.holdout_seal, and v3.lib.fit_contract standalone
    dist = tmp_path / "cowork_dist"
    build_cowork_plugin.build_plugin(out_dir=dist, include_mcp_bridge=False)
    scripts_dir = dist / "plugins" / "modeling-agentic" / "skills" / "policy-modeling" / "scripts"
    assert (scripts_dir / "v3" / "_contract_utils.py").is_file()
    assert (scripts_dir / "v3" / "lib" / "_fit" / "wape.py").is_file()
    assert (scripts_dir / "v3" / "adapters" / "_proc.py").is_file()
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

    assert tuple(int(x) for x in v3.__version__.split(".")[:3]) >= (4, 5, 5)
    plugin = json.loads((ROOT / "cowork-plugin" / ".claude-plugin" / "plugin.json").read_text(encoding="utf-8"))
    assert plugin["version"] == v3.__version__

    # Modularity bounds on refactored entrypoints & backend logic submodules (excludes pure JS asset module)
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
