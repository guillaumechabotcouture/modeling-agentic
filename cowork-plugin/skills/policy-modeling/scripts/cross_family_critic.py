#!/usr/bin/env python3
"""Stdlib-only Cross-Family Multi-LLM 3-Way Specialist Critic Engine.

Works symmetrically from Claude Desktop/Cowork, Claude Code, or OpenAI Codex:
  - Builds a prose-free structured study ledger (`v3_study_ledger.json`)
  - Runs 3 parallel specialist auditors:
      S1 math_code    (PROSE-FREE: model/*.py, decision_contract.yaml, calibration.json, ledger)
      S2 visual_cal   (MULTIMODAL, PROSE-FREE: base64 PNG figures + calibration_fit.csv + ledger)
      S3 policy_prose (scenarios.csv, sensitivity.json, answer.json, model_spec.yaml, report.md)
  - Supports multiple opposite-family providers in parallel:
      * `codex`  : local `codex exec` CLI (read-only, `--image` multimodal)
      * `openai` : OpenAI Chat Completions HTTPS API (`OPENAI_API_KEY`, multimodal image_url)
      * `gemini` : Google Gemini `generateContent` HTTPS API (`GEMINI_API_KEY`, multimodal inlineData)
      * `claude` : Anthropic Messages HTTPS API (`ANTHROPIC_API_KEY`, multimodal base64 image) or `claude -p`
  - Highlights cross-provider consensus HIGH findings and caps output to <=4 HIGH + <=2 MEDIUM.
  - Also exports a 1-click pasteable `output/external_critic_packet.md` for zero-key manual review.
"""
from __future__ import annotations

import argparse
import base64
import concurrent.futures
import csv
import hashlib
import json
import os
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

DEFAULT_MODELS = {
    "codex": os.environ.get("MA_CRITIC_CODEX_MODEL", "gpt-rosalind-astra"),
    "openai": os.environ.get("MA_CRITIC_OPENAI_MODEL", "gpt-6.2-sol-healthcare"),
    "gemini": os.environ.get("MA_CRITIC_GEMINI_MODEL", "gemini-2.5-pro"),
    "claude": os.environ.get("MA_CRITIC_CLAUDE_MODEL", "claude-fable-5-2"),
}
CODEX_FALLBACK_MODEL = os.environ.get("MA_CRITIC_CODEX_FALLBACK_MODEL", "gpt-6.2-sol-healthcare")


def load_env_file(path: Path | None) -> dict[str, str]:
    out: dict[str, str] = {}
    if path is None or not path.is_file():
        return out
    for raw in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k, v = k.strip(), v.strip().strip('"').strip("'")
        if k in ("OPENAI_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY", "ANTHROPIC_API_KEY") and v:
            out[k] = v
    return out


def _read_trunc(path: Path, max_chars: int = 18000) -> str:
    if not path.is_file():
        return ""
    txt = path.read_text(encoding="utf-8", errors="replace")
    return txt if len(txt) <= max_chars else txt[:max_chars] + f"\n... [truncated {len(txt) - max_chars} chars]"


def build_study_ledger(ws: Path) -> dict[str, Any]:
    out = ws / "output"
    ledger: dict[str, Any] = {
        "files_model": sorted(p.name for p in (ws / "model").glob("*.py")) if (ws / "model").is_dir() else [],
        "files_figures": sorted(p.name for p in out.glob("*.png")) if out.is_dir() else [],
    }
    if (ws / "decision_contract.yaml").is_file():
        ledger["decision_contract_yaml"] = _read_trunc(ws / "decision_contract.yaml", 5000)
    for fn, key, cap in (
        ("answer.json", "answer", 7000),
        ("calibration.json", "calibration", 9000),
        ("sensitivity.json", "sensitivity", 7000),
        ("v3_verify_report.json", "verifier", 5000),
    ):
        p = out / fn
        if p.is_file():
            raw = p.read_text(encoding="utf-8", errors="replace")
            try:
                obj = json.loads(raw)
                s = json.dumps(obj, indent=1)
                ledger[key] = obj if len(s) <= cap else s[:cap] + "... [truncated]"
            except Exception:
                ledger[key] = raw[:cap]

    cfp = out / "calibration_fit.csv"
    if cfp.is_file():
        by_ss: dict[str, list[dict[str, float]]] = {}
        with cfp.open(encoding="utf-8", errors="replace") as f:
            for row in csv.DictReader(f):
                sp = (row.get("split") or "unknown").strip().lower()
                mt = (row.get("metric") or "metric").strip()
                st = (row.get("stratum") or "").strip()
                k = f"{sp}:{mt}[{st}]" if st and st.lower() not in ("national", "all", "") else f"{sp}:{mt}"
                try:
                    obs = float(row["observed"])
                    mod = float(row.get("modeled") or row.get("predicted"))
                except (KeyError, TypeError, ValueError):
                    continue
                by_ss.setdefault(k, []).append({"obs": obs, "mod": mod})
        summary: dict[str, Any] = {}
        for k, pts in sorted(by_ss.items())[:25]:
            den = sum(abs(p["obs"]) for p in pts)
            wape = (sum(abs(p["mod"] - p["obs"]) for p in pts) / den) if den > 1e-12 else None
            summary[k] = {
                "n": len(pts),
                "wape": round(wape, 4) if wape is not None else None,
                "mean_obs": round(statistics.fmean(p["obs"] for p in pts), 4),
                "mean_mod": round(statistics.fmean(p["mod"] for p in pts), 4),
            }
        ledger["calibration_fit_summary"] = summary
    return ledger


def build_specialist_prompts(ws: Path, ledger: dict[str, Any]) -> dict[str, tuple[str, list[Path]]]:
    out = ws / "output"
    model_dir = ws / "model"
    ledger_json = json.dumps(ledger, indent=1)[:22000]

    # S1: Prose-free code + math + sampler
    py_chunks: list[str] = []
    if model_dir.is_dir():
        for pyf in sorted(model_dir.glob("*.py"))[:8]:
            py_chunks.append(f"### FILE: model/{pyf.name}\n```python\n{_read_trunc(pyf, 14000)}\n```")
    p_math = (
        "You are Specialist Auditor 1: Equations, Dynamics, Sampler & Comparator Code Auditor (PROSE-FREE).\n"
        "Audit ONLY the Python model code and structured ledger below for silent bugs:\n"
        "1. Time indexing, masks, compartment/lineage scope, units, conservative mass transfer (no non-conservative mass creation before normalization), impossible efficacy (>100%), or flat constant outputs; verify every risk-group, age-band, geographic, serotype, or resistant/imported-lineage modifier targets ONLY its exact documented compartment/subgroup/lineage.\n"
        "2. Calibration/Bayesian sampler correctness, holdout leakage, algebraic vs same-engine trial replay, "
        "MAP-centered priors passed to identifiability_report, or biological parameters drifting out of empirical range.\n"
        "3. Comparator/backbone symmetry, nested/phased portfolio inheritance, and secondary/sensitivity branch truncation or reference-denominator parity.\n"
        "Respond ONLY with valid JSON (max 3 HIGH issues):\n"
        '{"verdict": "PASS"|"REVISE", "summary": "<1-2 sentences>", "critical_issues": [{"id": "M-01", "severity": "HIGH", "axis": "math_sampler", "claim": "...", "evidence": "file:line/value", "fix": "..."}]}\n\n'
        f"## Study Ledger\n```json\n{ledger_json}\n```\n\n## Model Source Files\n" + "\n\n".join(py_chunks)
    )

    # S2: Multimodal Visual & Calibration (Prose-free)
    pngs = sorted(out.glob("*.png"))[:6] if out.is_dir() else []
    cal_csv = _read_trunc(out / "calibration_fit.csv", 14000)
    p_vis = (
        "You are Specialist Auditor 2: Multimodal Visual Figure & Calibration Forensics Auditor (PROSE-FREE).\n"
        "Inspect ALL attached PNG figure images alongside calibration_fit.csv and the study ledger:\n"
        "1. Calibration, Holdout & Rolling-Origin Credibility (HIGH): one-step-ahead filtered curves masking over-damped free-run trajectories, rolling-origin near-zero forecast collapse, "
        "free retroactive era-switch multipliers exploding or flat-lining at the train/holdout split, amplitude collapse, "
        ">12x noise-sponge PIs, wall-pinning, opposite-sign holdout trends, post-processed predictors replacing raw "
        "mechanistic holdout, or degenerate 1.0/0.0 stacking collapse.\n"
        "2. Chart Legibility & Visual Craft (MEDIUM): crowded >4-panel eye-charts, raw snake_case chart labels, "
        "crushed axes, clipped labels, overlapping legends/text, broken math rendering.\n"
        "Respond ONLY with valid JSON (max 2 HIGH + max 3 MEDIUM):\n"
        '{"verdict": "PASS"|"REVISE", "summary": "<1-2 sentences>", "critical_issues": [{"id": "V-01", "severity": "HIGH"|"MEDIUM", "axis": "calibration_visual|chart_craft", "claim": "...", "evidence": "figure/metric", "fix": "..."}]}\n\n'
        f"## Study Ledger\n```json\n{ledger_json}\n```\n\n## calibration_fit.csv\n```csv\n{cal_csv}\n```"
    )

    # S3: Policy, Budget Caps & Code-vs-Prose
    scen_csv = _read_trunc(out / "scenarios.csv", 14000)
    ms_yaml = _read_trunc(out / "model_spec.yaml", 7000)
    rep_md = _read_trunc(out / "report.md", 24000)
    p_pol = (
        "You are Specialist Auditor 3: Economic Decision, Budget-Cap & Code-vs-Prose Integrity Auditor.\n"
        "Inspect scenarios.csv, sensitivity.json, answer.json, model_spec.yaml, and report.md:\n"
        "1. Budget Caps, Like-for-Like Attribution & Frontier Integrity (HIGH): annual caps enforced per year (not decade averages), symmetric clinical backbones across all expansion arms, equal-budget / cap-feasible comparisons (never claiming modality dominance from unequal-spend arms), strict/extended dominance, price ceilings accounting for comparators/caps, and alignment between fixed-budget arms and the headline recommendation.\n"
        "2. Code-vs-Prose Contradictions (HIGH): direct mismatches across report.md, model_spec.yaml, scenarios.csv, sensitivity.json, and answer.json.\n"
        "Respond ONLY with valid JSON (max 2 HIGH issues):\n"
        '{"verdict": "PASS"|"REVISE", "summary": "<1-2 sentences>", "critical_issues": [{"id": "P-01", "severity": "HIGH", "axis": "policy_budget|code_vs_prose", "claim": "...", "evidence": "file/number", "fix": "..."}]}\n\n'
        f"## Study Ledger\n```json\n{ledger_json}\n```\n\n## model_spec.yaml\n```yaml\n{ms_yaml}\n```\n\n"
        f"## scenarios.csv\n```csv\n{scen_csv}\n```\n\n## report.md\n{rep_md}"
    )

    return {
        "math_code": (p_math, []),
        "visual_cal": (p_vis, pngs),
        "policy_prose": (p_pol, []),
    }


def extract_json_verdict(text: str) -> dict[str, Any]:
    if not text:
        return {"verdict": "ERROR", "summary": "Empty model response", "critical_issues": []}
    for m in reversed(list(re.finditer(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL))):
        try:
            obj = json.loads(m.group(1))
            if isinstance(obj, dict) and str(obj.get("verdict") or "").upper() in ("PASS", "REVISE"):
                return obj
        except ValueError:
            pass
    dec = json.JSONDecoder()
    pos = 0
    hits: list[dict[str, Any]] = []
    while True:
        idx = text.find("{", pos)
        if idx == -1:
            break
        try:
            obj, end = dec.raw_decode(text, idx)
            if isinstance(obj, dict) and str(obj.get("verdict") or "").upper() in ("PASS", "REVISE"):
                hits.append(obj)
            pos = max(idx + 1, end)
        except ValueError:
            pos = idx + 1
    if hits:
        return hits[-1]
    return {"verdict": "ERROR", "summary": "Unparseable non-JSON critic output", "critical_issues": []}


def _http_post_json(url: str, payload: dict[str, Any], headers: dict[str, str], timeout_s: int = 180) -> dict[str, Any]:
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json", **headers}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _img_b64(p: Path) -> str:
    return base64.b64encode(p.read_bytes()).decode("ascii")


def _codex_ro_sandbox_supported() -> bool:
    if sys.platform != "linux":
        return True
    try:
        r = subprocess.run(
            [sys.executable, "-c", "import ctypes; rc = ctypes.CDLL(None).unshare(0x10000000); raise SystemExit(0 if rc == 0 else 1)"],
            capture_output=True, timeout=5,
        )
        return r.returncode == 0
    except Exception:
        return False


def _codex_host_auth_exists() -> bool:
    try:
        return (Path.home() / ".codex" / "auth.json").is_file()
    except OSError:
        return False


_MODEL_PROXIMITY_RE = re.compile(
    r"(?:\bmodel\b.{0,48}\b(?:does not exist|is not supported|not supported)\b"
    r"|\b(?:does not exist|is not supported|not supported)\b.{0,48}\bmodel\b)",
    re.I,
)


def _snapshot_ro_hashes(root: Path, *, max_files: int = 2000, max_bytes: int = 5_000_000) -> dict[str, str]:
    """Fast SHA-256 snapshot of workspace files to detect read-only Codex mutations under Linux container fallback."""
    snap: dict[str, str] = {}
    if not root.is_dir():
        return snap
    skip_dirs = {".git", "__pycache__", ".venv", "node_modules", ".pytest_cache"}
    count = 0
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in skip_dirs]
        for fn in filenames:
            if count >= max_files:
                return snap
            p = Path(dirpath) / fn
            try:
                if p.is_symlink() or not p.is_file():
                    continue
                st = p.stat()
                rel = str(p.relative_to(root))
                if st.st_size > max_bytes:
                    snap[rel] = f"size:{st.st_size}:mtime:{int(st.st_mtime)}"
                else:
                    snap[rel] = hashlib.sha256(p.read_bytes()).hexdigest()
                count += 1
            except OSError:
                continue
    return snap


def _codex_model_access_error(rc: int, text: str) -> bool:
    if rc == 0:
        return False
    low = (text or "").lower()
    markers = (
        "model_not_found",
        "do not have access",
        "not supported when using codex with a chatgpt account",
        "unsupported_model",
        "model is not available",
        "invalid model",
        "unknown model",
        "access denied to model",
    )
    if any(m in low for m in markers):
        return True
    return bool(_MODEL_PROXIMITY_RE.search(low))


def _run_codex_critic_once(
    mdl: str,
    prompt: str,
    images: list[Path],
    *,
    ws: Path,
    env: dict[str, str],
    timeout_s: int,
    use_host_login: bool,
) -> tuple[int, str, str, list[str]]:
    sub_env = dict(env)
    if use_host_login:
        sub_env.pop("OPENAI_API_KEY", None)
    ro_sandbox = _codex_ro_sandbox_supported()
    pre_snap = _snapshot_ro_hashes(ws) if not ro_sandbox else {}
    with tempfile.TemporaryDirectory(prefix="ma_codex_critic_") as td:
        out_f = Path(td) / "last.txt"
        ro_flags = (
            ["--sandbox", "read-only", "-c", 'approval_policy="never"']
            if ro_sandbox
            else ["--dangerously-bypass-approvals-and-sandbox"]
        )
        cmd = [
            "codex", "exec", *ro_flags,
            "--skip-git-repo-check",
            "-m", mdl, "-o", str(out_f),
        ]
        for img in images[:4]:
            cmd += ["--image", str(img)]
        cmd.append("-")
        r = subprocess.run(cmd, input=prompt, text=True, capture_output=True, cwd=str(ws), env=sub_env, timeout=timeout_s)
        raw = out_f.read_text(encoding="utf-8", errors="replace") if out_f.is_file() else r.stdout
        mutations: list[str] = []
        if not ro_sandbox:
            post_snap = _snapshot_ro_hashes(ws)
            mutations = sorted(k for k in set(pre_snap) | set(post_snap) if pre_snap.get(k) != post_snap.get(k))
        return r.returncode, raw, (r.stderr or "") + "\n" + (r.stdout or ""), mutations


def call_provider(
    provider: str,
    prompt: str,
    images: list[Path],
    *,
    env: dict[str, str],
    ws: Path,
    model: str | None = None,
    timeout_s: int = 240,
) -> dict[str, Any]:
    prov = provider.lower().strip()
    mdl = model or DEFAULT_MODELS.get(prov, "")
    try:
        if prov == "codex":
            if not shutil.which("codex"):
                return {"verdict": "ERROR", "summary": "codex CLI not found in PATH", "critical_issues": []}
            host_login = _codex_host_auth_exists() and (
                mdl.lower().startswith("gpt-rosalind") or not env.get("OPENAI_API_KEY")
            )
            rc, raw, diag, mutations = _run_codex_critic_once(
                mdl, prompt, images, ws=ws, env=env, timeout_s=timeout_s, use_host_login=host_login
            )
            parsed = extract_json_verdict(raw)
            if (
                parsed.get("verdict") == "ERROR"
                and CODEX_FALLBACK_MODEL
                and CODEX_FALLBACK_MODEL != mdl
                and _codex_model_access_error(rc, diag)
            ):
                rc2, raw2, _, mutations2 = _run_codex_critic_once(
                    CODEX_FALLBACK_MODEL,
                    prompt,
                    images,
                    ws=ws,
                    env=env,
                    timeout_s=timeout_s,
                    use_host_login=not bool(env.get("OPENAI_API_KEY")),
                )
                parsed2 = extract_json_verdict(raw2)
                parsed2["model"] = CODEX_FALLBACK_MODEL
                parsed2["requested_model"] = mdl
                parsed2["fallback_triggered"] = True
                all_muts = sorted(set(mutations) | set(mutations2))
                if all_muts:
                    parsed2["read_only_mutations"] = all_muts
                return parsed2
            parsed["model"] = mdl
            parsed["fallback_triggered"] = False
            if mutations:
                parsed["read_only_mutations"] = mutations
            return parsed

        if prov == "openai":
            key = env.get("OPENAI_API_KEY", "")
            if not key:
                return {"verdict": "ERROR", "summary": "OPENAI_API_KEY not set", "critical_issues": []}
            content: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
            for img in images[:4]:
                content.append({"type": "image_url", "image_url": {"url": f"data:image/png;base64,{_img_b64(img)}"}})
            data = _http_post_json(
                "https://api.openai.com/v1/chat/completions",
                {"model": mdl, "messages": [{"role": "user", "content": content}], "temperature": 0.1},
                {"Authorization": f"Bearer {key}"},
                timeout_s=timeout_s,
            )
            txt = ((data.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
            return extract_json_verdict(txt)

        if prov == "gemini":
            key = env.get("GEMINI_API_KEY") or env.get("GOOGLE_API_KEY") or ""
            if not key:
                return {"verdict": "ERROR", "summary": "GEMINI_API_KEY not set", "critical_issues": []}
            parts: list[dict[str, Any]] = [{"text": prompt}]
            for img in images[:4]:
                parts.append({"inlineData": {"mimeType": "image/png", "data": _img_b64(img)}})
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{mdl}:generateContent"
            data = _http_post_json(url, {"contents": [{"parts": parts}]}, {"x-goog-api-key": key}, timeout_s=timeout_s)
            cand_parts = (((data.get("candidates") or [{}])[0].get("content") or {}).get("parts") or [])
            txt = "\n".join(str(p.get("text") or "") for p in cand_parts)
            return extract_json_verdict(txt)

        if prov == "claude":
            key = env.get("ANTHROPIC_API_KEY", "")
            if not key:
                return {"verdict": "ERROR", "summary": "ANTHROPIC_API_KEY not set", "critical_issues": []}
            content_c: list[dict[str, Any]] = []
            for img in images[:4]:
                content_c.append({
                    "type": "image",
                    "source": {"type": "base64", "media_type": "image/png", "data": _img_b64(img)},
                })
            content_c.append({"type": "text", "text": prompt})
            data = _http_post_json(
                "https://api.anthropic.com/v1/messages",
                {"model": mdl, "max_tokens": 4096, "messages": [{"role": "user", "content": content_c}]},
                {"x-api-key": key, "anthropic-version": "2023-06-01"},
                timeout_s=timeout_s,
            )
            txt = "\n".join(str(b.get("text") or "") for b in (data.get("content") or []) if b.get("type") == "text")
            return extract_json_verdict(txt)

        return {"verdict": "ERROR", "summary": f"Unknown provider: {provider}", "critical_issues": []}
    except (urllib.error.URLError, subprocess.TimeoutExpired, OSError, ValueError) as exc:
        return {"verdict": "ERROR", "summary": f"{prov} call failed: {exc}", "critical_issues": []}


def resolve_providers(requested: list[str], caller_family: str, env: dict[str, str]) -> list[str]:
    cf = caller_family.lower().strip()
    if not requested or requested == ["auto"]:
        cands: list[str] = []
        if cf != "openai":
            if shutil.which("codex") and (env.get("OPENAI_API_KEY") or _codex_host_auth_exists()):
                cands.append("codex")
            elif env.get("OPENAI_API_KEY"):
                cands.append("openai")
        if cf != "claude" and env.get("ANTHROPIC_API_KEY"):
            cands.append("claude")
        if cf != "gemini" and (env.get("GEMINI_API_KEY") or env.get("GOOGLE_API_KEY")):
            cands.append("gemini")
        return cands
    return [p.lower().strip() for p in requested if p.strip()]


def merge_multi_provider_issues(raw_results: dict[str, dict[str, Any]], max_high: int = 4, max_med: int = 2) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Merge specialist issues across 1+ providers, flagging cross-provider consensus and capping counts."""
    bucket: dict[str, dict[str, Any]] = {}
    for run_key, obj in raw_results.items():
        prov, spec = run_key.split(":", 1)
        for it in (obj.get("critical_issues") or []):
            if not isinstance(it, dict):
                continue
            claim = str(it.get("claim") or "").strip()
            if not claim:
                continue
            sig = re.sub(r"[^a-z0-9]+", " ", claim.lower()).strip()[:70]
            sev = str(it.get("severity") or "HIGH").upper()
            if sig in bucket:
                if prov not in bucket[sig]["providers"]:
                    bucket[sig]["providers"].append(prov)
                    bucket[sig]["consensus"] = len(bucket[sig]["providers"]) >= 2
                if sev == "HIGH":
                    bucket[sig]["severity"] = "HIGH"
            else:
                bucket[sig] = {
                    **it,
                    "severity": sev,
                    "specialist": spec,
                    "providers": [prov],
                    "consensus": False,
                }
    items = sorted(bucket.values(), key=lambda x: (0 if x["consensus"] else 1, 0 if x["severity"] == "HIGH" else 1))
    highs = [x for x in items if x["severity"] == "HIGH"][:max_high]
    meds = [x for x in items if x["severity"] != "HIGH"][:max_med]
    return highs, meds


def export_external_packet(ws: Path, ledger: dict[str, Any], prompts: dict[str, tuple[str, list[Path]]]) -> Path:
    out_p = ws / "output" / "external_critic_packet.md"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    parts = [
        "# External Cross-Family Critique Packet",
        "",
        "Paste any section below into **OpenAI ChatGPT/Codex** or **Google Gemini** (attach `output/*.png` for Specialist 2) for an independent cross-family red-team audit.",
        "",
    ]
    for name, (prompt, imgs) in prompts.items():
        img_note = f"\n*(Attach images: {', '.join(p.name for p in imgs)})*\n" if imgs else ""
        parts.append(f"---\n## Specialist: `{name}`{img_note}\n\n{prompt}\n")
    out_p.write_text("\n".join(parts), encoding="utf-8")
    return out_p


def run_critique(
    ws: Path,
    *,
    providers: list[str] | None = None,
    caller_family: str = "claude",
    env_file: Path | None = None,
    timeout_s: int = 240,
    export_packet_only: bool = False,
) -> dict[str, Any]:
    env = dict(os.environ)
    for k, v in load_env_file(env_file).items():
        env.setdefault(k, v)
    ledger = build_study_ledger(ws)
    (ws / "output").mkdir(parents=True, exist_ok=True)
    (ws / "output" / "v3_study_ledger.json").write_text(json.dumps(ledger, indent=2), encoding="utf-8")
    prompts = build_specialist_prompts(ws, ledger)

    if export_packet_only:
        pkt = export_external_packet(ws, ledger, prompts)
        return {"mode": "packet_export", "packet_path": str(pkt), "verdict": "SKIPPED", "critical_issues": []}

    active_provs = resolve_providers(providers or ["auto"], caller_family, env)
    if not active_provs:
        pkt = export_external_packet(ws, ledger, prompts)
        return {
            "mode": "no_external_provider",
            "verdict": "UNAVAILABLE",
            "summary": "No opposite-family API keys or CLI found; exported pasteable external_critic_packet.md.",
            "packet_path": str(pkt),
            "critical_issues": [],
        }

    raw_results: dict[str, dict[str, Any]] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(6, 3 * len(active_provs))) as ex:
        futs = {}
        for prov in active_provs:
            for spec, (prompt, imgs) in prompts.items():
                futs[ex.submit(call_provider, prov, prompt, imgs, env=env, ws=ws, timeout_s=timeout_s)] = f"{prov}:{spec}"
        for fut, key in futs.items():
            raw_results[key] = fut.result()

    highs, meds = merge_multi_provider_issues(raw_results)
    merged = highs + meds
    verdicts = {k: v.get("verdict") for k, v in raw_results.items()}
    any_revise = any(str(v).upper() == "REVISE" for v in verdicts.values())
    any_error = any(str(v).upper() == "ERROR" for v in verdicts.values())
    overall = "REVISE" if (any_revise and merged) else ("ERROR" if any_error else "PASS")
    report = {
        "mode": "cross_family_3way_specialists",
        "caller_family": caller_family,
        "providers": active_provs,
        "verdict": overall,
        "specialist_verdicts": verdicts,
        "n_high": len(highs),
        "n_medium": len(meds),
        "n_consensus": sum(1 for x in merged if x.get("consensus")),
        "critical_issues": merged,
        "raw_specialists": raw_results,
    }
    (ws / "cross_model_critique.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Multi-LLM 3-way specialist cross-family critic")
    ap.add_argument("--workspace", default=".")
    ap.add_argument("--providers", default="auto", help="Comma-separated: auto, codex, openai, gemini, claude")
    ap.add_argument("--caller-family", default="claude", choices=("claude", "openai", "gemini"))
    ap.add_argument("--env-file", default=None, help="Optional .env file with provider API keys")
    ap.add_argument("--timeout", type=int, default=240)
    ap.add_argument("--export-packet-only", action="store_true")
    args = ap.parse_args(argv)

    rep = run_critique(
        Path(args.workspace).resolve(),
        providers=[x.strip() for x in args.providers.split(",") if x.strip()],
        caller_family=args.caller_family,
        env_file=Path(args.env_file).resolve() if args.env_file else None,
        timeout_s=args.timeout,
        export_packet_only=args.export_packet_only,
    )
    print(json.dumps(rep, indent=2))
    return 0 if rep.get("verdict") != "ERROR" else 1


if __name__ == "__main__":
    raise SystemExit(main())
