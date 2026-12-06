#!/usr/bin/env python3
"""Zero-CDN self-contained interactive HTML5 + inline SVG/JS Modeling Workbench generator.

Reads any modeling-agentic v3 workspace (Stages 1-5, Standard or Deep Mode) and compiles
a single offline HTML5 file (`output/interactive_dashboard.html`) that renders directly
in Claude Desktop's Artifact/Preview panel AND in any desktop browser with zero external
network or CDN dependencies.
"""
from __future__ import annotations

import argparse
import base64
import csv
import html
import json
import math
from pathlib import Path
from typing import Any


def _safe_float(x: Any) -> float | None:
    try:
        v = float(x)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def _load_json(path: Path) -> Any:
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8", errors="replace"))
    except Exception:
        return None


def _load_text(path: Path, max_chars: int = 16000) -> str:
    if not path.is_file():
        return ""
    txt = path.read_text(encoding="utf-8", errors="replace")
    return txt if len(txt) <= max_chars else txt[:max_chars] + "\n... [truncated]"


def _load_calibration_fit(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8", errors="replace") as f:
        for r in csv.DictReader(f):
            obs = _safe_float(r.get("observed"))
            mod = _safe_float(r.get("modeled") if "modeled" in r else r.get("predicted"))
            if obs is None and mod is None:
                continue
            rows.append({
                "period": str(r.get("period") or r.get("year") or "").strip(),
                "stratum": str(r.get("stratum") or "national").strip() or "national",
                "metric": str(r.get("metric") or "metric").strip() or "metric",
                "split": str(r.get("split") or "train").strip().lower() or "train",
                "observed": obs,
                "modeled": mod,
                "ci_low": _safe_float(r.get("ci_low") or r.get("modeled_low") or r.get("lower")),
                "ci_high": _safe_float(r.get("ci_high") or r.get("modeled_high") or r.get("upper")),
            })
    return rows


def _load_scenarios(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8", errors="replace") as f:
        for r in csv.DictReader(f):
            pt = _safe_float(r.get("point") if "point" in r else r.get("value"))
            if pt is None:
                continue
            rows.append({
                "scenario": str(r.get("scenario") or r.get("strategy") or "").strip(),
                "metric": str(r.get("metric") or r.get("outcome") or "").strip(),
                "perspective": str(r.get("perspective") or "health_system").strip() or "health_system",
                "point": pt,
                "ci_low": _safe_float(r.get("ci_low")),
                "ci_high": _safe_float(r.get("ci_high")),
                "units": str(r.get("units") or "").strip(),
            })
    return rows


def _load_jsonl_tail(path: Path, max_rows: int = 80) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
            if isinstance(obj, dict):
                rows.append(obj)
        except ValueError:
            continue
    return rows[-max_rows:]


def _load_figures(out_dir: Path, max_figs: int = 12, max_bytes_each: int = 1_500_000) -> list[dict[str, str]]:
    if not out_dir.is_dir():
        return []
    figs: list[dict[str, str]] = []
    for p in sorted(out_dir.glob("*.png"))[:max_figs]:
        try:
            raw = p.read_bytes()
            if len(raw) > max_bytes_each:
                continue
            figs.append({
                "name": p.name,
                "title": p.stem.replace("_", " ").title(),
                "data_uri": "data:image/png;base64," + base64.b64encode(raw).decode("ascii"),
            })
        except OSError:
            continue
    return figs


def _infer_stage_status(ws: Path, out: Path) -> dict[str, Any]:
    explicit = _load_json(out / "study_status.json")
    if isinstance(explicit, dict) and explicit.get("completed"):
        return explicit
    done: list[str] = []
    if (ws / "decision_contract.yaml").is_file() or (ws / "data_collected" / "manifest.json").is_file():
        done.append("stage1")
    if (out / "calibration.json").is_file() and (out / "calibration_fit.csv").is_file():
        done.append("stage2a")
    if (out / "scenarios.csv").is_file() and (out / "answer.json").is_file():
        done.append("stage2b")
    vrep = _load_json(out / "v3_verify_report.json")
    if isinstance(vrep, dict) and vrep.get("ok"):
        done.append("stage3")
    if (ws / "cross_model_critique.json").is_file() or (out / "cross_model_critique.json").is_file():
        done.append("stage4")
    if (out / "publication_brief.md").is_file():
        done.append("stage5")
    return {
        "current_stage": done[-1] if done else "initialized",
        "completed": done,
        "mode": "deep" if (isinstance(_load_json(out / "calibration.json"), dict) and "ensemble_stacking" in (_load_json(out / "calibration.json") or {})) else "standard",
    }


def collect_workspace_payload(ws: Path) -> dict[str, Any]:
    out = (ws / "output") if (ws / "output").is_dir() else ws
    cal_doc = _load_json(out / "calibration.json") or {}
    sens_doc = _load_json(out / "sensitivity.json") or {}
    ans_doc = _load_json(out / "answer.json") or {}
    bib_doc = _load_json(out / "bibliography.json") or {}
    vrep = _load_json(out / "v3_verify_report.json") or _load_json(ws / "v3_verify_report.json")
    crit = _load_json(ws / "cross_model_critique.json") or _load_json(out / "cross_model_critique.json")

    ident_params: list[dict[str, Any]] = []
    raw_ip = ((cal_doc.get("identifiability") or {}).get("parameters") or {}) if isinstance(cal_doc, dict) else {}
    if isinstance(raw_ip, dict):
        for name, info in raw_ip.items():
            if not isinstance(info, dict):
                continue
            ident_params.append({
                "name": str(name),
                "post_median": _safe_float(info.get("post_median")),
                "post_ci95": info.get("post_ci95"),
                "contraction_pct": _safe_float(info.get("contraction_pct") or info.get("sd_contraction_pct")),
                "classification": str(info.get("classification") or info.get("status") or "unknown"),
                "boundary_hit": bool(info.get("boundary_hit") or info.get("wall_pinned") or False),
            })

    title = ws.name
    if isinstance(ans_doc, dict):
        dec = ans_doc.get("decisions") or {}
        if isinstance(dec, dict) and dec.get("title"):
            title = str(dec["title"])

    return {
        "title": title,
        "workspace_name": ws.name,
        "status": _infer_stage_status(ws, out),
        "answer": ans_doc if isinstance(ans_doc, dict) else {},
        "verifier": vrep if isinstance(vrep, dict) else None,
        "critique": crit if isinstance(crit, dict) else None,
        "calibration_meta": {
            "method": cal_doc.get("method") if isinstance(cal_doc, dict) else None,
            "holdout_validation": cal_doc.get("holdout_validation") if isinstance(cal_doc, dict) else None,
            "ensemble_stacking": cal_doc.get("ensemble_stacking") if isinstance(cal_doc, dict) else None,
            "identifiability_summary": {
                k: v for k, v in ((cal_doc.get("identifiability") or {}).items() if isinstance(cal_doc, dict) else [])
                if k != "parameters"
            },
            "identifiability_params": ident_params,
        },
        "calibration_fit": _load_calibration_fit(out / "calibration_fit.csv"),
        "scenarios": _load_scenarios(out / "scenarios.csv"),
        "structural_ensemble": sens_doc.get("structural_ensemble") if isinstance(sens_doc, dict) else None,
        "figures": _load_figures(out),
        "bibliography": {
            "papers": (bib_doc.get("papers") or []) if isinstance(bib_doc, dict) else [],
            "parameters": (bib_doc.get("parameters") or []) if isinstance(bib_doc, dict) else [],
        },
        "decision_contract_yaml": _load_text(ws / "decision_contract.yaml", 8000),
        "steering_log_md": _load_text(ws / "steering_log.md", 8000),
        "telemetry_events": (
            _load_jsonl_tail(out / "mcp_telemetry.jsonl", 60)
            + _load_jsonl_tail(out / "workflow_events.jsonl", 60)
        )[-80:],
    }


HTML_TEMPLATE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>__PAGE_TITLE__ — Modeling Workbench</title>
<style>
  :root {
    --navy:#0f2342; --navy2:#1a365d; --slate:#334155; --muted:#64748b;
    --bg:#f4f7fb; --card:#ffffff; --border:#dce4f0;
    --accent:#2563eb; --teal:#0d9488; --emerald:#15803d; --amber:#b45309; --red:#b91c1c;
    --ok-bg:#dcfce7; --warn-bg:#fef3c7; --err-bg:#fee2e2;
  }
  * { box-sizing:border-box; }
  body { margin:0; font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif; background:var(--bg); color:#1e293b; line-height:1.45; }
  header { background:linear-gradient(135deg,var(--navy),var(--navy2)); color:#fff; padding:18px 24px 14px; }
  header h1 { margin:0 0 6px; font-size:20px; font-weight:700; letter-spacing:-0.01em; }
  .sub { font-size:13px; opacity:.86; display:flex; gap:12px; flex-wrap:wrap; align-items:center; }
  .pill { display:inline-block; padding:2px 9px; border-radius:999px; font-size:11px; font-weight:600; background:rgba(255,255,255,.16); }
  .pill.ok { background:var(--ok-bg); color:var(--emerald); }
  .pill.warn { background:var(--warn-bg); color:var(--amber); }
  .pill.err { background:var(--err-bg); color:var(--red); }
  .rail { display:flex; gap:6px; margin-top:12px; flex-wrap:wrap; }
  .step { font-size:11px; padding:4px 10px; border-radius:6px; background:rgba(255,255,255,.12); color:#dbeafe; }
  .step.done { background:#059669; color:#fff; font-weight:600; }
  nav.tabs { display:flex; gap:4px; background:#fff; border-bottom:1px solid var(--border); padding:0 20px; position:sticky; top:0; z-index:10; }
  nav.tabs button { border:none; background:none; padding:12px 16px; font-size:13px; font-weight:600; color:var(--muted); cursor:pointer; border-bottom:2.5px solid transparent; }
  nav.tabs button.active { color:var(--accent); border-bottom-color:var(--accent); }
  main { max-width:1280px; margin:18px auto 48px; padding:0 20px; }
  .panel { display:none; }
  .panel.active { display:block; }
  .grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(260px,1fr)); gap:14px; margin-bottom:16px; }
  .card { background:var(--card); border:1px solid var(--border); border-radius:10px; padding:16px; margin-bottom:16px; box-shadow:0 1px 2px rgba(15,35,66,.04); }
  .card h2 { margin:0 0 10px; font-size:15px; color:var(--navy); display:flex; justify-content:space-between; align-items:center; }
  .kpi { font-size:24px; font-weight:700; color:var(--navy); margin-top:4px; }
  .kpi-lbl { font-size:11px; text-transform:uppercase; letter-spacing:.04em; color:var(--muted); font-weight:600; }
  .controls { display:flex; flex-wrap:wrap; gap:14px; align-items:flex-end; margin-bottom:14px; padding:12px; background:#f8fafc; border:1px solid var(--border); border-radius:8px; }
  .ctrl { display:flex; flex-direction:column; gap:4px; min-width:170px; }
  .ctrl label { font-size:11px; font-weight:600; color:var(--slate); text-transform:uppercase; }
  select, input[type=text], input[type=range] { font-size:13px; padding:6px 8px; border:1px solid #cbd5e1; border-radius:6px; background:#fff; }
  input[type=range] { padding:0; border:none; }
  button.btn { background:var(--accent); color:#fff; border:none; border-radius:6px; padding:7px 12px; font-size:12px; font-weight:600; cursor:pointer; }
  button.btn.sec { background:#e2e8f0; color:#1e293b; }
  table { width:100%; border-collapse:collapse; font-size:12.5px; }
  th, td { text-align:left; padding:7px 9px; border-bottom:1px solid #e2e8f0; }
  th { background:#f8fafc; color:var(--slate); font-weight:600; font-size:11.5px; position:sticky; top:0; }
  tr.opt-row { background:#eff6ff; font-weight:600; }
  tr.infeas { opacity:.48; }
  .svg-wrap { position:relative; width:100%; overflow-x:auto; }
  .tip { position:fixed; pointer-events:none; background:#0f172a; color:#f8fafc; padding:8px 10px; border-radius:6px; font-size:11.5px; display:none; z-index:100; max-width:280px; box-shadow:0 4px 12px rgba(0,0,0,.25); }
  .bar-row { display:grid; grid-template-columns:180px 1fr 90px; gap:10px; align-items:center; margin:6px 0; font-size:12px; }
  .bar-track { height:12px; background:#e2e8f0; border-radius:6px; overflow:hidden; }
  .bar-fill { height:100%; border-radius:6px; }
  .gallery { display:grid; grid-template-columns:repeat(auto-fit,minmax(320px,1fr)); gap:16px; }
  .fig-card { border:1px solid var(--border); border-radius:8px; overflow:hidden; background:#fff; cursor:pointer; }
  .fig-card img { width:100%; height:auto; display:block; background:#fff; }
  .fig-cap { padding:8px 12px; font-size:12px; font-weight:600; color:var(--navy); border-top:1px solid var(--border); }
  .lightbox { display:none; position:fixed; inset:0; background:rgba(15,23,42,.92); z-index:200; align-items:center; justify-content:center; flex-direction:column; padding:24px; }
  .lightbox.open { display:flex; }
  .lightbox img { max-width:94vw; max-height:84vh; border-radius:6px; background:#fff; }
  .lightbox .lb-cap { color:#f8fafc; margin-top:10px; font-size:13px; }
  pre.codebox { background:#0f172a; color:#e2e8f0; padding:12px; border-radius:8px; overflow:auto; max-height:260px; font-size:11.5px; }
  .issue-item { border:1px solid var(--border); border-radius:8px; padding:10px 12px; margin-bottom:8px; display:flex; gap:10px; align-items:flex-start; }
  .muted { color:var(--muted); font-size:12px; }
</style>
</head>
<body>
<header>
  <h1 id="hdr-title">modeling-agentic Interactive Workbench</h1>
  <div class="sub">
    <span class="pill" id="hdr-mode">MODE</span>
    <span class="pill" id="hdr-ver">v3.1.0</span>
    <span id="hdr-meta"></span>
  </div>
  <div class="rail" id="stage-rail"></div>
</header>

<nav class="tabs">
  <button class="active" data-tab="overview">1. Supervision &amp; Verification</button>
  <button data-tab="calibration">2. Calibration &amp; Identifiability</button>
  <button data-tab="policy">3. Policy &amp; Decision-Flip Sliders</button>
  <button data-tab="figures">4. Figures Gallery &amp; Evidence</button>
</nav>

<main>
  <section id="tab-overview" class="panel active">
    <div class="card">
      <h2>Executive Recommendation &amp; Headline Outputs</h2>
      <div id="rec-text" style="font-size:14px;margin-bottom:12px;"></div>
      <div class="grid" id="headline-kpis"></div>
    </div>
    <div class="card">
      <h2>v3 Deterministic Exit Verifier Gate <span id="ver-badge"></span></h2>
      <div class="grid" id="ver-metrics"></div>
      <div id="ver-issues"></div>
    </div>
    <div class="card" id="critique-card">
      <h2>Cross-Family Critique Triage <button class="btn" id="copy-steer-btn">Copy Selected Steering Prompt</button></h2>
      <div class="muted" style="margin-bottom:10px;">Select issues to repair, then click <b>Copy Selected Steering Prompt</b> and paste directly into your Cowork/Codex chat.</div>
      <div id="critique-list"></div>
    </div>
    <div class="grid">
      <div class="card"><h2>Decision Contract (`decision_contract.yaml`)</h2><pre class="codebox" id="contract-box"></pre></div>
      <div class="card"><h2>Human Steering Log (`steering_log.md`)</h2><pre class="codebox" id="steer-box"></pre></div>
    </div>
    <div class="card">
      <h2>MCP &amp; Workflow Telemetry Log</h2>
      <div id="tel-wrap"></div>
    </div>
  </section>

  <section id="tab-calibration" class="panel">
    <div class="card">
      <h2>Interactive Calibration &amp; Holdout Explorer</h2>
      <div class="controls">
        <div class="ctrl"><label>Metric</label><select id="cal-metric"></select></div>
        <div class="ctrl"><label>Stratum</label><select id="cal-stratum"></select></div>
        <div class="ctrl"><label>Y-Axis Scale</label><select id="cal-scale"><option value="linear">Linear</option><option value="log">Log10</option></select></div>
        <div class="ctrl"><label>Slice Fit Summary</label><div id="cal-slice-stats" class="muted"></div></div>
      </div>
      <div class="svg-wrap" id="cal-svg-wrap"></div>
    </div>
    <div class="grid">
      <div class="card"><h2>Prior-to-Posterior Contraction &amp; Identifiability</h2><div id="ident-bars"></div></div>
      <div class="card"><h2>Competing-Hypothesis Bayesian Stacking</h2><div id="stack-box"></div></div>
    </div>
  </section>

  <section id="tab-policy" class="panel">
    <div class="card">
      <h2>Interactive Cost-Effectiveness Frontier &amp; Live Decision-Flip Sliders</h2>
      <div class="controls">
        <div class="ctrl"><label>Perspective</label><select id="pol-persp"></select></div>
        <div class="ctrl"><label>Cost Metric</label><select id="pol-cost"></select></div>
        <div class="ctrl"><label>Health Effect Metric</label><select id="pol-eff"></select></div>
        <div class="ctrl" style="min-width:220px;"><label>WTP Threshold: <span id="wtp-val"></span></label><input type="range" id="wtp-slider" min="0" max="5000" step="25" value="500" /></div>
        <div class="ctrl" style="min-width:220px;"><label>Cost / Budget Cap: <span id="cap-val">No cap</span></label><input type="range" id="cap-slider" min="0" max="100" step="1" value="100" /></div>
        <div class="ctrl" id="hyp-ctrl" style="display:none;min-width:220px;"><label>Structural Weight H1 ↔ H2: <span id="hyp-val"></span></label><input type="range" id="hyp-slider" min="0" max="100" step="5" value="50" /></div>
      </div>
      <div class="grid" id="pol-kpis"></div>
      <div class="grid">
        <div class="card" style="margin:0;"><h2>Cost-Effectiveness Plane &amp; Live WTP Ray</h2><div class="svg-wrap" id="ce-svg-wrap"></div></div>
        <div class="card" style="margin:0;"><h2>Net Monetary Benefit (NMB) Ranking at Current WTP</h2><div id="nmb-bars"></div></div>
      </div>
    </div>
    <div class="card">
      <h2>All Policy Scenarios (`scenarios.csv`) <input type="text" id="scen-filter" placeholder="Filter scenario or metric..." style="width:240px;" /></h2>
      <div style="max-height:380px;overflow:auto;"><table id="scen-table"><thead><tr><th>Scenario</th><th>Metric</th><th>Perspective</th><th>Point</th><th>95% UI</th><th>Units</th></tr></thead><tbody></tbody></table></div>
    </div>
  </section>

  <section id="tab-figures" class="panel">
    <div class="card">
      <h2>High-DPI Figures Gallery (Click Any Figure to Zoom)</h2>
      <div class="gallery" id="fig-gallery"></div>
    </div>
    <div class="grid">
      <div class="card"><h2>Verified Bibliography (`bibliography.json`)</h2><div style="max-height:320px;overflow:auto;"><table id="bib-table"><thead><tr><th>Year</th><th>Authors</th><th>Title</th><th>DOI / PMID</th></tr></thead><tbody></tbody></table></div></div>
      <div class="card"><h2>Parameter Provenance Registry</h2><div style="max-height:320px;overflow:auto;"><table id="param-table"><thead><tr><th>Parameter</th><th>Value</th><th>Units</th><th>Source</th></tr></thead><tbody></tbody></table></div></div>
    </div>
  </section>
</main>

<div class="tip" id="tooltip"></div>
<div class="lightbox" id="lightbox" onclick="closeLB()"><img id="lb-img" src="" alt="" /><div class="lb-cap" id="lb-cap"></div></div>

<script id="ma-data" type="application/json">__PAYLOAD_JSON__</script>
<script>
const D = JSON.parse(document.getElementById("ma-data").textContent);
const $ = s => document.querySelector(s);
const esc = s => String(s ?? "").replace(/[&<>"]/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));
const fmt = v => {
  if (v === null || v === undefined || !isFinite(v)) return "—";
  const a = Math.abs(v);
  if (a >= 1e9) return (v/1e9).toFixed(2) + "B";
  if (a >= 1e6) return (v/1e6).toFixed(2) + "M";
  if (a >= 1e4) return Math.round(v).toLocaleString();
  if (a >= 100) return v.toFixed(1);
  if (a >= 1) return v.toFixed(2);
  return v.toPrecision(3);
};

// Tabs
document.querySelectorAll("nav.tabs button").forEach(btn => {
  btn.onclick = () => {
    document.querySelectorAll("nav.tabs button").forEach(b => b.classList.remove("active"));
    document.querySelectorAll(".panel").forEach(p => p.classList.remove("active"));
    btn.classList.add("active");
    $("#tab-" + btn.dataset.tab).classList.add("active");
  };
});

// Header & Stage Rail
$("#hdr-title").textContent = D.title || D.workspace_name;
$("#hdr-mode").textContent = "MODE: " + String((D.status && D.status.mode) || "standard").toUpperCase();
$("#hdr-meta").textContent = `${(D.calibration_fit||[]).length} cal rows · ${(D.scenarios||[]).length} scenario rows · ${(D.figures||[]).length} figures`;
const STAGES = [["stage1","1. Forensics"],["stage2a","2a. Calibrate"],["stage2b","2b. Policy"],["stage3","3. Verify"],["stage4","4. Critique"],["stage5","5. Publish"]];
const doneSet = new Set((D.status && D.status.completed) || []);
$("#stage-rail").innerHTML = STAGES.map(([id,lbl]) => `<span class="step ${doneSet.has(id)?'done':''}">${doneSet.has(id)?'✓ ':'○ '}${lbl}</span>`).join("");

// Tab 1: Overview, Verifier, Critique Triage
const dec = (D.answer && D.answer.decisions) || {};
$("#rec-text").textContent = dec.primary_recommendation || dec.recommendation || D.answer.recommendation || "Run /modeling-agentic:policy to populate headline recommendations.";
const scals = (D.answer && D.answer.scalar_outputs) || {};
$("#headline-kpis").innerHTML = Object.entries(scals).slice(0, 8).map(([k,v]) =>
  `<div class="card" style="margin:0;padding:12px;"><div class="kpi-lbl">${esc(k.replace(/_/g," "))}</div><div class="kpi">${typeof v==="number"?fmt(v):esc(v)}</div></div>`
).join("") || `<div class="muted">No scalar_outputs in answer.json yet.</div>`;

if (D.verifier) {
  const ok = !!D.verifier.ok;
  $("#ver-badge").innerHTML = `<span class="pill ${ok?'ok':'err'}">${ok?'PASS':'FAIL'}</span>`;
  const m = D.verifier.metrics || {};
  const cards = [
    ["Clean-Room Repro", m.repro_rc === 0 ? `PASS (${m.repro_seconds ?? '?'}s)` : String(m.repro_rc ?? "Not run")],
    ["Model Spec Slots", m.model_spec_slots_valid || m.model_spec_slots_present || "—"],
    ["Scalar Traceability", m.answer_report_numeric_match ? `${m.answer_report_numeric_match} (${m.answer_report_numeric_match_pct}%)` : "—"],
    ["Holdout / Train WAPE", `${m.holdout_wape ?? '—'} / ${m.train_wape ?? '—'}`],
    ["ESS / R-hat", `${m.cal_ess ?? '—'} / ${m.cal_rhat_max ?? '—'}`],
    ["Datasets / Citations", `${m.n_datasets_verified ?? '—'} / ${m.n_bib_refs ?? '—'}`],
  ];
  $("#ver-metrics").innerHTML = cards.map(([l,v]) => `<div class="card" style="margin:0;padding:10px;"><div class="kpi-lbl">${esc(l)}</div><div style="font-size:16px;font-weight:700;margin-top:4px;">${esc(v)}</div></div>`).join("");
  const hf = D.verifier.hard_failures || [], wn = D.verifier.warnings || [];
  let htmlI = "";
  if (hf.length) htmlI += `<div style="margin-top:10px;"><b style="color:var(--red);">Hard Failures (${hf.length}):</b><ul>${hf.map(x=>`<li>${esc(x)}</li>`).join("")}</ul></div>`;
  if (wn.length) htmlI += `<div style="margin-top:8px;"><b style="color:var(--amber);">Warnings (${wn.length}):</b><ul>${wn.slice(0,8).map(x=>`<li>${esc(x)}</li>`).join("")}</ul></div>`;
  $("#ver-issues").innerHTML = htmlI || `<div class="muted" style="margin-top:8px;">Zero hard failures or warnings.</div>`;
} else {
  $("#ver-badge").innerHTML = `<span class="pill warn">NOT YET RUN</span>`;
  $("#ver-metrics").innerHTML = `<div class="muted">Run <code>/modeling-agentic:verify</code> to execute clean-room verification.</div>`;
}

const critIssues = (D.critique && D.critique.critical_issues) || [];
if (critIssues.length) {
  $("#critique-list").innerHTML = critIssues.map((it, idx) => {
    const sev = String(it.severity || "HIGH").toUpperCase();
    const provs = Array.isArray(it.providers) ? it.providers.join("+") : (it.specialist || "critic");
    return `<div class="issue-item">
      <input type="checkbox" class="crit-cb" data-idx="${idx}" ${sev==='HIGH'?'checked':''} style="margin-top:4px;" />
      <div>
        <div><span class="pill ${sev==='HIGH'?'err':'warn'}">${esc(sev)}</span> <span class="pill">${esc(provs)}</span> ${it.consensus?'<span class="pill ok">CONSENSUS</span>':''} <b>${esc(it.id||'')} ${esc(it.claim||'')}</b></div>
        <div class="muted" style="margin-top:3px;"><b>Evidence:</b> ${esc(it.evidence||'—')}</div>
        <div style="font-size:12px;margin-top:3px;"><b>Proposed fix:</b> ${esc(it.fix||'—')}</div>
      </div>
    </div>`;
  }).join("");
} else {
  $("#critique-list").innerHTML = `<div class="muted">No open critique issues yet. Run <code>/modeling-agentic:critique</code> for 3-way cross-family review.</div>`;
}
$("#copy-steer-btn").onclick = () => {
  const fixIds = [], noteIds = [];
  document.querySelectorAll(".crit-cb").forEach(cb => {
    const it = critIssues[Number(cb.dataset.idx)];
    const label = `${it.id || ('#'+(Number(cb.dataset.idx)+1))} (${(it.claim||'').slice(0,60)})`;
    (cb.checked ? fixIds : noteIds).push(label);
  });
  const msg = `Steering decision from Interactive Workbench:\n- Fix in code & re-verify: ${fixIds.length ? fixIds.join('; ') : 'none'}\n- Document as scope limitation (do not rebuild): ${noteIds.length ? noteIds.join('; ') : 'none'}`;
  if (navigator.clipboard) navigator.clipboard.writeText(msg);
  $("#copy-steer-btn").textContent = "Copied Steering Prompt!";
  setTimeout(() => $("#copy-steer-btn").textContent = "Copy Selected Steering Prompt", 1800);
};
$("#contract-box").textContent = D.decision_contract_yaml || "(decision_contract.yaml not yet created)";
$("#steer-box").textContent = D.steering_log_md || "(steering_log.md empty — steer anytime in chat)";
const telEvs = (D.telemetry_events || []).filter(e => e.event !== "tool_start");
if (telEvs.length) {
  $("#tel-wrap").innerHTML = `<div style="max-height:240px;overflow:auto;"><table><thead><tr><th>UTC Time</th><th>Event / Tool</th><th>Client</th><th>Status</th><th>Wall</th><th>Summary</th></tr></thead><tbody>` +
    telEvs.slice().reverse().map(e => {
      const st = String(e.status || "");
      const cls = st === "ok" ? "ok" : (st === "error" ? "err" : "warn");
      const summary = e.error ? e.error : (e.outcome ? JSON.stringify(e.outcome) : (e.summary || ""));
      return `<tr><td class="mono">${esc(e.ts_utc || "")}</td><td class="mono">${esc(e.tool || e.event || "")}</td><td>${esc(e.client_name || "")}</td><td><span class="pill ${cls}">${esc(st || "info")}</span></td><td class="mono">${e.wall_s !== undefined ? esc(e.wall_s + "s") : "—"}</td><td style="font-size:11.5px;">${esc(String(summary).slice(0, 140))}</td></tr>`;
    }).join("") + `</tbody></table></div>`;
} else {
  $("#tel-wrap").innerHTML = `<div class="muted">No MCP or workflow telemetry recorded for this workspace yet.</div>`;
}

// Tooltip helper
const tip = $("#tooltip");
function showTip(ev, htmlTxt) {
  tip.innerHTML = htmlTxt;
  tip.style.display = "block";
  tip.style.left = Math.min(window.innerWidth - 290, ev.clientX + 14) + "px";
  tip.style.top = Math.min(window.innerHeight - 120, ev.clientY + 14) + "px";
}
function hideTip() { tip.style.display = "none"; }

// Tab 2: Calibration Explorer
const calRows = D.calibration_fit || [];
const calMetrics = [...new Set(calRows.map(r => r.metric))].sort();
$("#cal-metric").innerHTML = calMetrics.map(m => `<option value="${esc(m)}">${esc(m)}</option>`).join("") || `<option value="">(no data)</option>`;
function updateCalStrata() {
  const m = $("#cal-metric").value;
  const strata = [...new Set(calRows.filter(r => r.metric === m).map(r => r.stratum))].sort();
  $("#cal-stratum").innerHTML = strata.map(s => `<option value="${esc(s)}">${esc(s)}</option>`).join("");
  renderCalChart();
}
function renderCalChart() {
  const m = $("#cal-metric").value, st = $("#cal-stratum").value, isLog = $("#cal-scale").value === "log";
  let pts = calRows.filter(r => r.metric === m && r.stratum === st);
  if (!pts.length) { $("#cal-svg-wrap").innerHTML = `<div class="muted">No calibration_fit.csv rows found yet.</div>`; return; }
  pts.sort((a,b) => {
    const na = Number(a.period), nb = Number(b.period);
    return (isFinite(na) && isFinite(nb)) ? na - nb : a.period.localeCompare(b.period);
  });
  // Compute WAPE & coverage
  const wapeOf = arr => {
    const us = arr.filter(p => p.observed !== null && p.modeled !== null);
    const den = us.reduce((s,p)=>s+Math.abs(p.observed),0);
    return den > 1e-12 ? (us.reduce((s,p)=>s+Math.abs(p.modeled-p.observed),0)/den) : null;
  };
  const tr = pts.filter(p => p.split === "train" || p.split === "fit" || p.split === "calibration");
  const ho = pts.filter(p => p.split !== "train" && p.split !== "fit" && p.split !== "calibration");
  const covPts = pts.filter(p => p.observed !== null && p.ci_low !== null && p.ci_high !== null);
  const covIn = covPts.filter(p => p.observed >= p.ci_low && p.observed <= p.ci_high).length;
  const wTr = wapeOf(tr), wHo = wapeOf(ho);
  $("#cal-slice-stats").innerHTML = `<b>n=${pts.length}</b> · Train WAPE: <b>${wTr!==null?(wTr*100).toFixed(1)+'%':'—'}</b> · Holdout WAPE: <b>${wHo!==null?(wHo*100).toFixed(1)+'%':'—'}</b> · 95% PI Cov: <b>${covPts.length?covIn+'/'+covPts.length:'—'}</b>`;

  const W = 820, H = 310, P = {l:64, r:24, t:20, b:46};
  const vals = [];
  pts.forEach(p => [p.observed, p.modeled, p.ci_low, p.ci_high].forEach(v => { if (v !== null && (!isLog || v > 0)) vals.push(v); }));
  if (!vals.length) { $("#cal-svg-wrap").innerHTML = `<div class="muted">No positive values for log scale; switch to Linear.</div>`; return; }
  const tf = v => isLog ? Math.log10(Math.max(v, 1e-9)) : v;
  let ymin = Math.min(...vals.map(tf)), ymax = Math.max(...vals.map(tf));
  if (Math.abs(ymax - ymin) < 1e-9) { ymin -= 1; ymax += 1; }
  const pad = (ymax - ymin) * 0.1; ymin -= pad; ymax += pad;
  const sx = i => P.l + (pts.length === 1 ? (W-P.l-P.r)/2 : i * (W-P.l-P.r)/(pts.length-1));
  const sy = v => P.t + (ymax - tf(v)) * (H-P.t-P.b)/(ymax - ymin);

  let svg = `<svg viewBox="0 0 ${W} ${H}" width="100%" style="max-height:330px;background:#fff;border:1px solid var(--border);border-radius:8px;">`;
  // Holdout shade
  const firstHo = pts.findIndex(p => p.split !== "train" && p.split !== "fit" && p.split !== "calibration");
  if (firstHo >= 0) {
    const x0 = firstHo > 0 ? (sx(firstHo-1)+sx(firstHo))/2 : P.l;
    svg += `<rect x="${x0}" y="${P.t}" width="${W-P.r-x0}" height="${H-P.t-P.b}" fill="#fef3c7" opacity="0.45"/>`;
    svg += `<text x="${x0+6}" y="${P.t+14}" font-size="11" fill="#92400e" font-weight="600">Holdout</text>`;
  }
  // Y grid
  for (let k=0; k<=4; k++) {
    const yv = ymin + k*(ymax-ymin)/4;
    const yp = P.t + (ymax - yv)*(H-P.t-P.b)/(ymax-ymin);
    const lbl = isLog ? fmt(Math.pow(10, yv)) : fmt(yv);
    svg += `<line x1="${P.l}" y1="${yp}" x2="${W-P.r}" y2="${yp}" stroke="#e2e8f0" stroke-dasharray="3,3"/>`;
    svg += `<text x="${P.l-8}" y="${yp+4}" font-size="10.5" fill="#64748b" text-anchor="end">${esc(lbl)}</text>`;
  }
  // 95% PI polygon
  const bandPts = pts.map((p,i)=>({i,lo:p.ci_low,hi:p.ci_high})).filter(b => b.lo!==null && b.hi!==null && (!isLog || (b.lo>0 && b.hi>0)));
  if (bandPts.length >= 2) {
    const top = bandPts.map(b => `${sx(b.i)},${sy(b.hi)}`).join(" ");
    const bot = bandPts.slice().reverse().map(b => `${sx(b.i)},${sy(b.lo)}`).join(" ");
    svg += `<polygon points="${top} ${bot}" fill="#93c5fd" opacity="0.35"/>`;
  }
  // Modeled line
  const modPts = pts.map((p,i)=>({i,v:p.modeled})).filter(b => b.v!==null && (!isLog || b.v>0));
  if (modPts.length >= 2) {
    svg += `<polyline fill="none" stroke="#2563eb" stroke-width="2.4" points="${modPts.map(b=>`${sx(b.i)},${sy(b.v)}`).join(" ")}"/>`;
  }
  // Observed points & X labels
  const stepLbl = Math.max(1, Math.ceil(pts.length / 10));
  pts.forEach((p, i) => {
    const x = sx(i);
    if (i % stepLbl === 0 || i === pts.length - 1) {
      svg += `<text x="${x}" y="${H-16}" font-size="10.5" fill="#475569" text-anchor="middle">${esc(p.period)}</text>`;
    }
    if (p.observed !== null && (!isLog || p.observed > 0)) {
      const inPi = (p.ci_low === null || p.ci_high === null) || (p.observed >= p.ci_low && p.observed <= p.ci_high);
      const col = inPi ? "#0f766e" : "#dc2626";
      svg += `<circle cx="${x}" cy="${sy(p.observed)}" r="4.5" fill="${col}" stroke="#fff" stroke-width="1.2" class="cal-pt" data-i="${i}" style="cursor:pointer;"/>`;
    }
  });
  svg += `</svg>`;
  $("#cal-svg-wrap").innerHTML = svg;
  document.querySelectorAll(".cal-pt").forEach(el => {
    const p = pts[Number(el.dataset.i)];
    el.onmousemove = ev => showTip(ev, `<b>${esc(p.period)} (${esc(p.split)})</b><br>Observed: <b>${fmt(p.observed)}</b><br>Modeled: <b>${fmt(p.modeled)}</b><br>95% PI: [${fmt(p.ci_low)}, ${fmt(p.ci_high)}]`);
    el.onmouseleave = hideTip;
  });
}
$("#cal-metric").onchange = updateCalStrata;
$("#cal-stratum").onchange = renderCalChart;
$("#cal-scale").onchange = renderCalChart;
if (calMetrics.length) updateCalStrata(); else renderCalChart();

// Identifiability bars
const ip = (D.calibration_meta && D.calibration_meta.identifiability_params) || [];
$("#ident-bars").innerHTML = ip.length ? ip.map(p => {
  const pct = Math.max(0, Math.min(100, p.contraction_pct ?? 0));
  const isDc = String(p.classification).toLowerCase().includes("data");
  const col = p.boundary_hit ? "var(--red)" : (isDc ? "var(--teal)" : "var(--amber)");
  return `<div class="bar-row"><div title="${esc(p.name)}"><b>${esc(p.name)}</b><div class="muted">med=${fmt(p.post_median)}</div></div><div class="bar-track"><div class="bar-fill" style="width:${pct}%;background:${col};"></div></div><div><span class="pill ${p.boundary_hit?'err':(isDc?'ok':'warn')}">${pct.toFixed(0)}%</span></div></div>`;
}).join("") : `<div class="muted">No identifiability parameters found in calibration.json yet.</div>`;

// Bayesian stacking card
const stObj = D.calibration_meta && D.calibration_meta.ensemble_stacking;
if (stObj && stObj.weights) {
  const rows = Object.entries(stObj.weights).map(([k,w]) => `<div class="bar-row"><b>${esc(k)}</b><div class="bar-track"><div class="bar-fill" style="width:${(w*100).toFixed(1)}%;background:var(--accent);"></div></div><b>${(w*100).toFixed(1)}%</b></div>`).join("");
  $("#stack-box").innerHTML = rows + `<div class="muted" style="margin-top:8px;">Stacked LPD: <b>${fmt(stObj.stacked_lpd)}</b> · Effective K: <b>${fmt(stObj.effective_n_models)}</b></div>`;
} else {
  $("#stack-box").innerHTML = `<div class="muted">Single-structure Standard Mode (enable <code>mode: deep</code> for H1/H2 Student-t Bayesian stacking).</div>`;
}

// Tab 3: Policy Frontier & Live Decision-Flip Sliders
const scenRows = D.scenarios || [];
const persps = [...new Set(scenRows.map(r => r.perspective))].sort();
const allScenMetrics = [...new Set(scenRows.map(r => r.metric))].sort();
$("#pol-persp").innerHTML = persps.map(p => `<option value="${esc(p)}">${esc(p)}</option>`).join("") || `<option value="health_system">health_system</option>`;
const costGuess = allScenMetrics.find(m => /inc.*cost|net.*cost|budget|total.*cost|program.*cost/i.test(m) && !/icer/i.test(m)) || allScenMetrics[0] || "";
const effGuess = allScenMetrics.find(m => /daly.*avert|qaly.*avert|death.*avert|case.*avert|p_interruption|p_eradication/i.test(m)) || allScenMetrics[1] || allScenMetrics[0] || "";
$("#pol-cost").innerHTML = allScenMetrics.map(m => `<option value="${esc(m)}" ${m===costGuess?'selected':''}>${esc(m)}</option>`).join("");
$("#pol-eff").innerHTML = allScenMetrics.map(m => `<option value="${esc(m)}" ${m===effGuess?'selected':''}>${esc(m)}</option>`).join("");

// Detect multi-hypothesis __H1 / __H2 arms
const hasH1H2 = scenRows.some(r => /__h1$/i.test(r.scenario)) && scenRows.some(r => /__h2$/i.test(r.scenario));
if (hasH1H2) { $("#hyp-ctrl").style.display = "flex"; }

function renderPolicy() {
  const persp = $("#pol-persp").value, cm = $("#pol-cost").value, em = $("#pol-eff").value;
  const wtp = Number($("#wtp-slider").value);
  const capPct = Number($("#cap-slider").value);
  const wH1 = Number($("#hyp-slider").value) / 100.0;
  $("#wtp-val").textContent = "$" + wtp.toLocaleString() + " / unit";
  $("#hyp-val").textContent = `${Math.round(wH1*100)}% H1 / ${Math.round((1-wH1)*100)}% H2`;

  const sub = scenRows.filter(r => r.perspective === persp);
  const byScen = {};
  sub.forEach(r => { (byScen[r.scenario] = byScen[r.scenario] || {})[r.metric] = r; });
  const primaryArms = Object.keys(byScen).filter(s => !/__(h\d+|sens_|tier_)/i.test(s)).sort();
  const arms = primaryArms.map(s => {
    let cRow = byScen[s][cm], eRow = byScen[s][em];
    if (hasH1H2 && byScen[s+"__H1"] && byScen[s+"__H2"] && byScen[s+"__H1"][cm] && byScen[s+"__H2"][cm] && byScen[s+"__H1"][em] && byScen[s+"__H2"][em]) {
      const cVal = wH1 * byScen[s+"__H1"][cm].point + (1-wH1) * byScen[s+"__H2"][cm].point;
      const eVal = wH1 * byScen[s+"__H1"][em].point + (1-wH1) * byScen[s+"__H2"][em].point;
      return { name: s, cost: cVal, eff: eVal, cLo: null, cHi: null, eLo: null, eHi: null };
    }
    if (!cRow || !eRow) return null;
    return { name: s, cost: cRow.point, eff: eRow.point, cLo: cRow.ci_low, cHi: cRow.ci_high, eLo: eRow.ci_low, eHi: eRow.ci_high };
  }).filter(Boolean);

  if (!arms.length) {
    $("#pol-kpis").innerHTML = `<div class="muted">Select a matching Perspective, Cost Metric, and Health Effect Metric to render the interactive frontier.</div>`;
    $("#ce-svg-wrap").innerHTML = ""; $("#nmb-bars").innerHTML = ""; return;
  }
  const maxCost = Math.max(...arms.map(a => Math.max(0, a.cost)), 1);
  const capVal = capPct >= 100 ? Infinity : (maxCost * capPct / 100.0);
  $("#cap-val").textContent = capPct >= 100 ? "No cap" : ("$" + fmt(capVal));

  arms.forEach(a => { a.nmb = wtp * a.eff - a.cost; a.feasible = a.cost <= capVal + 1e-6; });
  const feas = arms.filter(a => a.feasible);
  const best = (feas.length ? feas : arms).slice().sort((a,b) => b.nmb - a.nmb)[0];
  const se = D.structural_ensemble || {};
  $("#pol-kpis").innerHTML = [
    ["Optimal Strategy (Current Sliders)", best ? best.name : "—"],
    ["Optimal NMB", best ? "$" + fmt(best.nmb) : "—"],
    ["Feasible Strategies", `${feas.length} / ${arms.length}`],
    ["Structural Minimax Regret", se.minimax_regret_strategy || "—"],
  ].map(([l,v]) => `<div class="card" style="margin:0;padding:12px;"><div class="kpi-lbl">${esc(l)}</div><div style="font-size:16px;font-weight:700;color:var(--navy);margin-top:4px;">${esc(v)}</div></div>`).join("");

  // CE Plane SVG
  const W = 540, H = 300, P = {l:64, r:22, t:18, b:44};
  const xs = arms.map(a=>a.eff), ys = arms.map(a=>a.cost);
  let xmin = Math.min(0, ...xs), xmax = Math.max(...xs) * 1.12 || 1;
  let ymin = Math.min(0, ...ys), ymax = Math.max(...ys) * 1.12 || 1;
  const sx = v => P.l + (v - xmin)*(W-P.l-P.r)/(xmax - xmin);
  const sy = v => P.t + (ymax - v)*(H-P.t-P.b)/(ymax - ymin);
  let svg = `<svg viewBox="0 0 ${W} ${H}" width="100%" style="background:#fff;border:1px solid var(--border);border-radius:8px;">`;
  for (let k=0; k<=4; k++) {
    const xv = xmin + k*(xmax-xmin)/4, yv = ymin + k*(ymax-ymin)/4;
    svg += `<line x1="${sx(xv)}" y1="${P.t}" x2="${sx(xv)}" y2="${H-P.b}" stroke="#f1f5f9"/>`;
    svg += `<line x1="${P.l}" y1="${sy(yv)}" x2="${W-P.r}" y2="${sy(yv)}" stroke="#e2e8f0" stroke-dasharray="3,3"/>`;
    svg += `<text x="${sx(xv)}" y="${H-14}" font-size="10" fill="#64748b" text-anchor="middle">${fmt(xv)}</text>`;
    svg += `<text x="${P.l-8}" y="${sy(yv)+4}" font-size="10" fill="#64748b" text-anchor="end">${fmt(yv)}</text>`;
  }
  // WTP ray through origin
  if (wtp > 0) {
    const rayX = Math.min(xmax, ymax / wtp);
    svg += `<line x1="${sx(0)}" y1="${sy(0)}" x2="${sx(rayX)}" y2="${sy(rayX*wtp)}" stroke="#0d9488" stroke-width="1.6" stroke-dasharray="5,4"/>`;
  }
  // Budget cap line
  if (isFinite(capVal) && capVal >= ymin && capVal <= ymax) {
    svg += `<line x1="${P.l}" y1="${sy(capVal)}" x2="${W-P.r}" y2="${sy(capVal)}" stroke="#dc2626" stroke-width="1.5" stroke-dasharray="4,3"/>`;
  }
  arms.forEach((a, i) => {
    const isOpt = best && a.name === best.name;
    const col = !a.feasible ? "#94a3b8" : (isOpt ? "#2563eb" : "#0f766e");
    svg += `<circle cx="${sx(a.eff)}" cy="${sy(a.cost)}" r="${isOpt?7.5:5.5}" fill="${col}" stroke="#fff" stroke-width="1.5" class="ce-pt" data-i="${i}" style="cursor:pointer;"/>`;
    svg += `<text x="${sx(a.eff)+9}" y="${sy(a.cost)+3}" font-size="10.5" fill="${col}" font-weight="${isOpt?'700':'500'}">${esc(a.name.slice(0,22))}</text>`;
  });
  svg += `</svg>`;
  $("#ce-svg-wrap").innerHTML = svg;
  document.querySelectorAll(".ce-pt").forEach(el => {
    const a = arms[Number(el.dataset.i)];
    el.onmousemove = ev => showTip(ev, `<b>${esc(a.name)}</b><br>Effect: <b>${fmt(a.eff)}</b><br>Cost: <b>$${fmt(a.cost)}</b><br>NMB @ WTP: <b>$${fmt(a.nmb)}</b><br>Status: ${a.feasible?'Feasible':'Over Budget Cap'}`);
    el.onmouseleave = hideTip;
  });

  // NMB bars
  const sorted = arms.slice().sort((a,b) => b.nmb - a.nmb);
  const maxAbs = Math.max(...sorted.map(a => Math.abs(a.nmb)), 1);
  $("#nmb-bars").innerHTML = sorted.map(a => {
    const w = Math.max(2, Math.abs(a.nmb)/maxAbs*100);
    const isOpt = best && a.name === best.name;
    const col = !a.feasible ? "#94a3b8" : (a.nmb >= 0 ? (isOpt?"#2563eb":"#0d9488") : "#dc2626");
    return `<div class="bar-row" style="${!a.feasible?'opacity:.5':''}"><div title="${esc(a.name)}">${isOpt?'★ ':''}<b>${esc(a.name.slice(0,24))}</b></div><div class="bar-track"><div class="bar-fill" style="width:${w.toFixed(1)}%;background:${col};"></div></div><div style="text-align:right;font-weight:600;">$${fmt(a.nmb)}</div></div>`;
  }).join("");
}
["#pol-persp","#pol-cost","#pol-eff","#wtp-slider","#cap-slider","#hyp-slider"].forEach(s => $(s).oninput = renderPolicy);
renderPolicy();

// Scenarios table
function renderScenTable() {
  const q = ($("#scen-filter").value || "").toLowerCase();
  const rows = scenRows.filter(r => !q || r.scenario.toLowerCase().includes(q) || r.metric.toLowerCase().includes(q) || r.perspective.toLowerCase().includes(q)).slice(0, 250);
  $("#scen-table tbody").innerHTML = rows.map(r =>
    `<tr><td><b>${esc(r.scenario)}</b></td><td>${esc(r.metric)}</td><td>${esc(r.perspective)}</td><td>${fmt(r.point)}</td><td>[${fmt(r.ci_low)}, ${fmt(r.ci_high)}]</td><td>${esc(r.units)}</td></tr>`
  ).join("") || `<tr><td colspan="6" class="muted">No matching rows.</td></tr>`;
}
$("#scen-filter").oninput = renderScenTable;
renderScenTable();

// Tab 4: Figures Gallery & Bibliography
const figs = D.figures || [];
$("#fig-gallery").innerHTML = figs.length ? figs.map((f, i) =>
  `<div class="fig-card" onclick="openLB(${i})"><img src="${f.data_uri}" alt="${esc(f.name)}" /><div class="fig-cap">${esc(f.title)} <span class="muted">(${esc(f.name)})</span></div></div>`
).join("") : `<div class="muted">No PNG figures found in output/ yet.</div>`;
let curLB = 0;
function openLB(i) { curLB = i; $("#lb-img").src = figs[i].data_uri; $("#lb-cap").textContent = `${figs[i].title} (${figs[i].name}) — Press Esc to close, ←/→ to browse`; $("#lightbox").classList.add("open"); }
function closeLB() { $("#lightbox").classList.remove("open"); }
document.addEventListener("keydown", e => {
  if (!$("#lightbox").classList.contains("open")) return;
  if (e.key === "Escape") closeLB();
  if (e.key === "ArrowRight" && figs.length) openLB((curLB + 1) % figs.length);
  if (e.key === "ArrowLeft" && figs.length) openLB((curLB - 1 + figs.length) % figs.length);
});

const papers = (D.bibliography && D.bibliography.papers) || [];
$("#bib-table tbody").innerHTML = papers.map(p => {
  const doi = p.doi ? `<a href="https://doi.org/${encodeURIComponent(p.doi)}" target="_blank">${esc(p.doi)}</a>` : "";
  const pmid = p.pmid ? ` PMID:${esc(p.pmid)}` : "";
  return `<tr><td>${esc(p.year||'')}</td><td>${esc(p.authors||'')}</td><td>${esc(p.title||'')}</td><td>${doi}${pmid}</td></tr>`;
}).join("") || `<tr><td colspan="4" class="muted">No bibliography entries yet.</td></tr>`;

const params = (D.bibliography && D.bibliography.parameters) || [];
$("#param-table tbody").innerHTML = params.map(p =>
  `<tr><td><b>${esc(p.name||p.id||'')}</b></td><td>${typeof p.value==='number'?fmt(p.value):esc(p.value??p.point??'—')}</td><td>${esc(p.units||'')}</td><td>${esc(p.source||p.citation||'')}</td></tr>`
).join("") || `<tr><td colspan="4" class="muted">No parameter provenance entries yet.</td></tr>`;
</script>
</body>
</html>
"""


def build_dashboard(workspace: str | Path, out_html: str | Path | None = None) -> dict[str, Any]:
    ws = Path(workspace).resolve()
    out_p = Path(out_html).resolve() if out_html else (ws / "output" / "interactive_dashboard.html")
    out_p.parent.mkdir(parents=True, exist_ok=True)
    payload = collect_workspace_payload(ws)
    safe_json = json.dumps(payload, separators=(",", ":")).replace("</", "<\\/")
    doc = (
        HTML_TEMPLATE
        .replace("__PAGE_TITLE__", html.escape(str(payload.get("title") or ws.name)))
        .replace("__PAYLOAD_JSON__", safe_json)
    )
    out_p.write_text(doc, encoding="utf-8")
    return {
        "out_html": str(out_p),
        "bytes": len(doc.encode("utf-8")),
        "n_cal_rows": len(payload["calibration_fit"]),
        "n_scenario_rows": len(payload["scenarios"]),
        "n_figures": len(payload["figures"]),
        "n_papers": len(payload["bibliography"]["papers"]),
        "completed_stages": payload["status"].get("completed", []),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build zero-CDN interactive HTML5 modeling workbench")
    ap.add_argument("--workspace", default=".", help="Workspace directory containing output/")
    ap.add_argument("--out", default=None, help="Output HTML path (default: <workspace>/output/interactive_dashboard.html)")
    args = ap.parse_args(argv)
    stats = build_dashboard(args.workspace, args.out)
    print(json.dumps(stats, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
