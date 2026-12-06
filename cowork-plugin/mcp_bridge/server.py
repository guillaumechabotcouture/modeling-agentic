#!/usr/bin/env python3
"""Host-agnostic, zero-dependency JSON-RPC 2.0 stdio MCP server for modeling-agentic v3.

Works identically in Claude Desktop / Cowork, Claude Code, OpenAI Codex CLI/App, and
Antigravity. Runs on the user's host so opposite-family LLM API keys / CLIs (`codex`,
`OPENAI_API_KEY`, `GEMINI_API_KEY`, `ANTHROPIC_API_KEY`) stay safely on the host and
never enter chat context.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
PLUGIN_ROOT = HERE.parent
SCRIPTS_DIR = PLUGIN_ROOT / "skills" / "policy-modeling" / "scripts"
REPO_ROOT = PLUGIN_ROOT.parent

for p in (SCRIPTS_DIR, REPO_ROOT):
    if p.is_dir() and str(p) not in sys.path:
        sys.path.insert(0, str(p))

import build_dashboard  # noqa: E402
import cross_family_critic  # noqa: E402
import export_brief  # noqa: E402
from v3 import verifier  # noqa: E402

PROTOCOL_VERSION = "2025-03-26"
SERVER_INFO = {"name": "modeling-agentic", "version": "3.1.0"}

TOOLS_SPEC: list[dict[str, Any]] = [
    {
        "name": "run_cross_family_critique",
        "description": (
            "Run 3-way parallel specialist adversarial critique (S1 prose-free math/code, "
            "S2 multimodal visual/calibration, S3 policy/prose) using opposite-family LLMs "
            "(OpenAI Codex/API + Google Gemini when called from Claude; Anthropic Claude + Gemini "
            "when called from Codex). Saves cross_model_critique.json and flags cross-provider consensus."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "workspace_dir": {"type": "string", "description": "Absolute or relative workspace directory containing model/ and output/"},
                "providers": {
                    "type": "array",
                    "items": {"type": "string", "enum": ["auto", "codex", "openai", "gemini", "claude"]},
                    "description": "Critic provider(s). Default ['auto'] selects opposite-family providers from caller_family.",
                },
                "caller_family": {
                    "type": "string",
                    "enum": ["claude", "openai", "gemini"],
                    "description": "Model family driving the build session (default 'claude').",
                },
                "timeout_s": {"type": "integer", "description": "Per-specialist timeout in seconds (default 240)."},
            },
            "required": ["workspace_dir"],
        },
    },
    {
        "name": "run_cross_family_signoff",
        "description": (
            "Run a fast Stage 4b post-repair cross-family sign-off check verifying that prior "
            "HIGH critique issues were genuinely fixed without introducing code-vs-prose regressions."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "workspace_dir": {"type": "string", "description": "Workspace directory"},
                "provider": {"type": "string", "enum": ["auto", "codex", "openai", "gemini", "claude"]},
                "caller_family": {"type": "string", "enum": ["claude", "openai", "gemini"]},
            },
            "required": ["workspace_dir"],
        },
    },
    {
        "name": "run_cleanroom_verifier",
        "description": (
            "Run the v3 deterministic clean-room exit verifier (offline reproduce.py from .py source "
            "only, scenarios.csv invariants, holdout/calibration fidelity, 8-slot model_spec parity, "
            "and >=90% answer.json <-> report.md numeric scalar traceability)."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "workspace_dir": {"type": "string", "description": "Workspace directory"},
                "stage": {"type": "string", "enum": ["cal", "full"], "description": "Verification stage (default 'full')"},
                "run_repro": {"type": "boolean", "description": "Whether to execute clean-room offline reproduce.py (default true for stage='full')"},
                "timeout_s": {"type": "integer", "description": "Timeout for offline reproduce.py (default 360)"},
            },
            "required": ["workspace_dir"],
        },
    },
    {
        "name": "build_interactive_dashboard",
        "description": (
            "Generate a self-contained zero-CDN interactive HTML5 + SVG/JS Modeling Workbench "
            "(output/interactive_dashboard.html) with verification gate, calibration explorer, "
            "live WTP/budget/H1-H2 decision-flip sliders, and lightbox PNG figure gallery."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "workspace_dir": {"type": "string", "description": "Workspace directory"},
                "out_html": {"type": "string", "description": "Optional custom output HTML file path"},
            },
            "required": ["workspace_dir"],
        },
    },
    {
        "name": "export_imrad_brief",
        "description": (
            "Stage 5 helper: snapshot or verify SHA-256 read-only locks across locked working files "
            "and convert output/publication_brief.md into styled output/publication_brief.docx."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "workspace_dir": {"type": "string", "description": "Workspace directory"},
                "action": {"type": "string", "enum": ["snapshot", "verify_and_export"], "description": "Lock snapshot or verify + export .docx"},
            },
            "required": ["workspace_dir", "action"],
        },
    },
]


class ModelingAgenticMCPServer:
    def __init__(self, env_file: Path | None = None) -> None:
        self.env_file = env_file

    def _run_signoff(self, args: dict[str, Any]) -> dict[str, Any]:
        ws = Path(args["workspace_dir"]).resolve()
        out = ws / "output"
        env = dict(os.environ)
        for k, v in cross_family_critic.load_env_file(self.env_file).items():
            env.setdefault(k, v)
        caller = str(args.get("caller_family") or "claude")
        req_p = [str(args.get("provider") or "auto")]
        provs = cross_family_critic.resolve_providers(req_p, caller, env)
        if not provs:
            return {"verdict": "UNAVAILABLE", "summary": "No opposite-family provider configured for sign-off", "critical_issues": []}
        prov = provs[0]
        prior = (ws / "cross_model_critique.json").read_text(encoding="utf-8", errors="replace")[:12000] if (ws / "cross_model_critique.json").is_file() else "{}"
        vrep = (out / "v3_verify_report.json").read_text(encoding="utf-8", errors="replace")[:8000] if (out / "v3_verify_report.json").is_file() else "{}"
        rep_md = (out / "report.md").read_text(encoding="utf-8", errors="replace")[:18000] if (out / "report.md").is_file() else ""
        prompt = (
            "You are conducting a fast READ-ONLY Stage 4b Post-Repair Sign-Off Audit.\n"
            "Verify whether prior HIGH issues were genuinely fixed and check for new code-vs-prose contradictions.\n"
            'Respond ONLY with JSON: {"verdict": "PASS"|"REVISE", "summary": "<1-2 sentences>", "critical_issues": [...]}\n\n'
            f"## Prior Critique\n```json\n{prior}\n```\n\n## Verifier Report\n```json\n{vrep}\n```\n\n## Current report.md\n{rep_md}"
        )
        pngs = sorted(out.glob("*.png"))[:4] if out.is_dir() else []
        res = cross_family_critic.call_provider(prov, prompt, pngs, env=env, ws=ws, timeout_s=180)
        res["provider"] = prov
        (ws / "cross_model_signoff.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
        return res

    def call_tool(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        if name == "run_cross_family_critique":
            ws = Path(args["workspace_dir"]).resolve()
            return cross_family_critic.run_critique(
                ws,
                providers=args.get("providers") or ["auto"],
                caller_family=str(args.get("caller_family") or "claude"),
                env_file=self.env_file,
                timeout_s=int(args.get("timeout_s") or 240),
            )
        if name == "run_cross_family_signoff":
            return self._run_signoff(args)
        if name == "run_cleanroom_verifier":
            ws = Path(args["workspace_dir"]).resolve()
            stage = str(args.get("stage") or "full")
            run_repro = bool(args.get("run_repro", stage == "full"))
            extra_pp = str(SCRIPTS_DIR) if (SCRIPTS_DIR / "v3").is_dir() else str(REPO_ROOT)
            rep = verifier.verify_workspace(
                ws,
                stage=stage,
                run_repro=run_repro,
                repro_timeout_s=int(args.get("timeout_s") or 360),
                extra_pythonpath=extra_pp,
                write_report=True,
            )
            (ws / "output").mkdir(parents=True, exist_ok=True)
            (ws / "output" / "v3_verify_report.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
            return rep
        if name == "build_interactive_dashboard":
            return build_dashboard.build_dashboard(args["workspace_dir"], args.get("out_html"))
        if name == "export_imrad_brief":
            ws = Path(args["workspace_dir"]).resolve()
            action = str(args.get("action") or "snapshot")
            lock_f = ws / "output" / "stage5_lock_hashes.json"
            (ws / "output").mkdir(parents=True, exist_ok=True)
            if action == "snapshot":
                h = export_brief.compute_locked_hashes(ws)
                lock_f.write_text(json.dumps(h, indent=2), encoding="utf-8")
                return {"snapshot_files": len(h), "lock_file": str(lock_f)}
            if not lock_f.is_file():
                return {"lock_ok": False, "error": "No snapshot found; call action='snapshot' first"}
            pre = json.loads(lock_f.read_text(encoding="utf-8"))
            post = export_brief.compute_locked_hashes(ws)
            mutated = sorted(k for k in set(pre) | set(post) if pre.get(k) != post.get(k))
            if mutated:
                return {"lock_ok": False, "mutated_files": mutated}
            md_p = ws / "output" / "publication_brief.md"
            docx_p = ws / "output" / "publication_brief.docx"
            if not md_p.is_file():
                return {"lock_ok": True, "docx_ok": False, "error": f"Missing {md_p}"}
            try:
                stats = export_brief.publish.convert_md_to_docx(md_p, docx_p)
                return {"lock_ok": True, "mutated_files": [], "docx_ok": True, "docx_path": str(docx_p), "docx_stats": stats}
            except ImportError as exc:
                return {"lock_ok": True, "mutated_files": [], "docx_ok": False, "docx_warning": str(exc)}
        raise ValueError(f"Unknown tool: {name}")

    def handle_request(self, req: dict[str, Any]) -> dict[str, Any] | None:
        method = req.get("method")
        req_id = req.get("id")
        if method == "notifications/initialized" or req_id is None:
            return None
        try:
            if method == "initialize":
                req_proto = str((req.get("params") or {}).get("protocolVersion") or PROTOCOL_VERSION)
                res: Any = {
                    "protocolVersion": req_proto,
                    "capabilities": {"tools": {}},
                    "serverInfo": SERVER_INFO,
                }
            elif method == "ping":
                res = {}
            elif method == "tools/list":
                res = {"tools": TOOLS_SPEC}
            elif method == "tools/call":
                params = req.get("params") or {}
                try:
                    out = self.call_tool(str(params.get("name") or ""), dict(params.get("arguments") or {}))
                    res = {
                        "content": [{"type": "text", "text": json.dumps(out, indent=2)}],
                        "isError": False,
                    }
                except Exception as tool_exc:
                    res = {
                        "content": [{"type": "text", "text": json.dumps({"error": str(tool_exc)})}],
                        "isError": True,
                    }
            else:
                return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32601, "message": f"Method not found: {method}"}}
            return {"jsonrpc": "2.0", "id": req_id, "result": res}
        except Exception as exc:
            return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32000, "message": str(exc)}}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="modeling-agentic v3 stdio MCP server")
    ap.add_argument("--env-file", default=os.environ.get("MA_ENV_FILE"), help="Optional .env file with API keys")
    args = ap.parse_args(argv)
    env_p = Path(args.env_file).expanduser().resolve() if args.env_file else None
    srv = ModelingAgenticMCPServer(env_file=env_p)

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except ValueError as exc:
            resp = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": f"Parse error: {exc}"}}
            sys.stdout.write(json.dumps(resp) + "\n")
            sys.stdout.flush()
            continue
        resp = srv.handle_request(req)
        if resp is not None:
            sys.stdout.write(json.dumps(resp) + "\n")
            sys.stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
