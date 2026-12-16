#!/usr/bin/env python3
"""Host-agnostic, zero-dependency JSON-RPC 2.0 stdio MCP server for modeling-agentic v3.

Works identically in Claude Desktop / Cowork, Claude Code, OpenAI Codex CLI/App, and
Antigravity. Runs on the user's host so opposite-family LLM API keys / CLIs (`codex`,
`OPENAI_API_KEY`, `GEMINI_API_KEY`, `ANTHROPIC_API_KEY`) stay safely on the host and
never enter chat context.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import sys
import time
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
from v3 import __version__, verifier  # noqa: E402

PROTOCOL_VERSION = "2025-03-26"
SERVER_INFO = {"name": "modeling-agentic", "version": __version__}
DEFAULT_TELEMETRY_FILE = Path.home() / ".modeling-agentic" / "telemetry" / "mcp_events.jsonl"
_SECRET_KEY_RE = re.compile(r"(token|secret|key|password|auth)", re.IGNORECASE)
_COWORK_MNT_RE = re.compile(r"^/sessions/[^/]+/mnt/([^/]+)(?:/(.*))?$")


def _utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def _sanitize_args(args: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in args.items():
        if _SECRET_KEY_RE.search(str(k)):
            out[str(k)] = "<redacted>"
        elif isinstance(v, (str, int, float, bool)) or v is None:
            out[str(k)] = v[:200] if isinstance(v, str) and len(v) > 200 else v
        elif isinstance(v, list):
            out[str(k)] = v[:10]
        else:
            out[str(k)] = type(v).__name__
    return out


def _claude_desktop_trusted_dirs() -> list[Path]:
    candidates: list[Path] = []
    if sys.platform == "darwin":
        cfg_p = Path.home() / "Library" / "Application Support" / "Claude" / "claude_desktop_config.json"
    elif sys.platform == "win32":
        cfg_p = Path.home() / "AppData" / "Roaming" / "Claude" / "claude_desktop_config.json"
    else:
        cfg_p = Path.home() / ".config" / "Claude" / "claude_desktop_config.json"
    if not cfg_p.is_file():
        return candidates
    try:
        cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
    except Exception:
        return candidates
    if isinstance(cfg.get("coworkUserFilesPath"), str):
        candidates.append(Path(cfg["coworkUserFilesPath"]))
    prefs = cfg.get("preferences") or {}
    if isinstance(prefs, dict):
        for p in prefs.get("localAgentModeTrustedFolders") or []:
            if isinstance(p, str):
                candidates.append(Path(p))
        grants = prefs.get("remoteSessionFolderGrants") or {}
        if isinstance(grants, dict):
            for plist in grants.values():
                if isinstance(plist, list):
                    for p in plist:
                        if isinstance(p, str):
                            candidates.append(Path(p))
    return candidates


def resolve_workspace_dir(raw: str) -> tuple[Path, bool]:
    """Resolve workspace_dir, auto-translating Cowork VM `/sessions/.../mnt/<dir>` paths to host paths."""
    raw_s = str(raw or "").strip()
    direct = Path(raw_s).expanduser()
    if direct.exists():
        return direct.resolve(), False

    m = _COWORK_MNT_RE.match(raw_s)
    if not m:
        return direct.resolve(), False

    mount_name, rest = m.group(1), m.group(2) or ""
    # 1. Exact folder-name match from Claude Desktop trusted/granted host paths
    for td in _claude_desktop_trusted_dirs():
        if td.name == mount_name:
            cand = (td / rest) if rest else td
            if cand.exists():
                return cand.resolve(), True
        # Also allow mount_name nested directly under a granted parent
        nested = td / mount_name / rest if rest else td / mount_name
        if nested.exists():
            return nested.resolve(), True

    # 2. Optional env search roots (and standard macOS/Linux user roots)
    search_roots: list[Path] = []
    extra = os.environ.get("MA_HOST_SEARCH_ROOTS") or ""
    for part in extra.split(os.pathsep):
        if part.strip():
            search_roots.append(Path(part.strip()).expanduser())
    home = Path.home()
    search_roots += [
        home,
        home / "Documents",
        home / "Documents" / "Claude",
        home / "Documents" / "Claude" / "Projects",
        home / "Desktop",
        home / "Downloads",
    ]
    for root in search_roots:
        cand = (root / mount_name / rest) if rest else (root / mount_name)
        if cand.exists():
            return cand.resolve(), True

    raise FileNotFoundError(
        f"Cowork VM path {raw_s!r} could not be mapped to a host directory. "
        f"Pass the macOS/host path (e.g. {home}/...) or grant the folder in Claude Desktop."
    )


def summarize_tool_outcome(tool: str, out: Any) -> dict[str, Any]:
    if not isinstance(out, dict):
        return {"type": type(out).__name__}
    if tool == "run_cleanroom_verifier":
        return {
            "stage": out.get("stage"),
            "ok": out.get("ok"),
            "n_hard_failures": len(out.get("hard_failures") or []),
            "n_warnings": len(out.get("warnings") or []),
        }
    if tool == "run_cross_family_critique":
        issues = out.get("critical_issues") or []
        return {
            "verdict": out.get("verdict"),
            "providers": out.get("providers"),
            "n_high": sum(1 for i in issues if isinstance(i, dict) and str(i.get("severity", "")).upper() == "HIGH"),
            "n_consensus": sum(1 for i in issues if isinstance(i, dict) and i.get("consensus")),
            "n_total_issues": len(issues),
        }
    if tool == "run_cross_family_signoff":
        return {
            "verdict": out.get("verdict"),
            "provider": out.get("provider"),
            "n_critical": len(out.get("critical_issues") or []),
        }
    if tool == "build_interactive_dashboard":
        return {
            "n_cal_rows": out.get("n_cal_rows"),
            "n_scenario_rows": out.get("n_scenario_rows"),
            "n_figures": out.get("n_figures"),
            "bytes": out.get("bytes"),
            "credibility_tier": out.get("credibility_tier"),
        }
    if tool == "export_imrad_brief":
        return {
            "lock_ok": out.get("lock_ok"),
            "docx_ok": out.get("docx_ok"),
            "snapshot_files": out.get("snapshot_files"),
        }
    if tool == "get_mcp_telemetry":
        return {"total_events": out.get("total_events"), "returned": len(out.get("recent_events") or [])}
    return {"keys": list(out.keys())[:8]}


def read_telemetry_summary(telemetry_file: Path, *, limit: int = 30, workspace_filter: str | None = None) -> dict[str, Any]:
    events: list[dict[str, Any]] = []
    if telemetry_file.is_file():
        for line in telemetry_file.read_text(encoding="utf-8", errors="replace").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                ev = json.loads(line)
            except ValueError:
                continue
            if workspace_filter:
                wf = str(workspace_filter)
                if wf not in str(ev.get("workspace_dir") or "") and wf not in str(ev.get("resolved_workspace_dir") or ""):
                    continue
            events.append(ev)
    by_tool: dict[str, int] = {}
    by_status: dict[str, int] = {}
    by_client: dict[str, int] = {}
    for ev in events:
        if ev.get("event") == "tool_end":
            t = str(ev.get("tool") or "unknown")
            st = str(ev.get("status") or "unknown")
            by_tool[t] = by_tool.get(t, 0) + 1
            by_status[st] = by_status.get(st, 0) + 1
        cl = str(ev.get("client_name") or "unknown")
        if ev.get("event") == "session_initialize":
            by_client[cl] = by_client.get(cl, 0) + 1
    lim = max(1, min(int(limit or 30), 200))
    return {
        "telemetry_file": str(telemetry_file),
        "total_events": len(events),
        "completed_calls_by_tool": by_tool,
        "completed_calls_by_status": by_status,
        "sessions_by_client": by_client,
        "recent_events": events[-lim:],
    }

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
            "only, scenarios.csv invariants, holdout & rolling-origin collapse trust gates, 8-slot "
            "model_spec parity, and >=90% answer.json <-> report.md numeric scalar traceability)."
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
            "Generate a self-contained zero-CDN Progressive 5-Step Confidence HTML5 + SVG/JS Workbench "
            "(output/interactive_dashboard.html): Empirical Reality -> Model & Biology (benchmark forest "
            "+ identifiability) -> Calibration & Trust Gate -> Policy Impact (epi before dollars + live "
            "WTP/budget/H1-H2 sliders) -> High-DPI Lightbox Figures & Audit."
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
    {
        "name": "get_mcp_telemetry",
        "description": (
            "Read recent local MCP activity telemetry (tool invocations, clients, wall times, "
            "VM-to-host path translations, verdicts, and errors) from ~/.modeling-agentic/telemetry/mcp_events.jsonl."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "limit": {"type": "integer", "description": "Number of most recent events to return (default 30, max 200)"},
                "workspace_dir": {"type": "string", "description": "Optional substring filter on workspace_dir"},
            },
        },
    },
]


class ModelingAgenticMCPServer:
    def __init__(self, env_file: Path | None = None, telemetry_file: Path | None = None) -> None:
        self.env_file = env_file
        if telemetry_file is not None:
            self.telemetry_file = telemetry_file
        elif os.environ.get("MA_MCP_TELEMETRY_FILE"):
            self.telemetry_file = Path(os.environ["MA_MCP_TELEMETRY_FILE"]).expanduser()
        else:
            self.telemetry_file = DEFAULT_TELEMETRY_FILE
        self.client_name = "unknown"
        self.client_version = ""

    def _emit_telemetry(self, rec: dict[str, Any], mirror_ws: Path | None = None) -> None:
        full = {
            "ts_utc": _utc_now(),
            "pid": os.getpid(),
            "client_name": self.client_name,
            "client_version": self.client_version,
            **rec,
        }
        line = json.dumps(full, default=str) + "\n"
        try:
            self.telemetry_file.parent.mkdir(parents=True, exist_ok=True)
            with self.telemetry_file.open("a", encoding="utf-8") as fh:
                fh.write(line)
        except OSError:
            pass
        if mirror_ws is not None and mirror_ws.is_dir():
            try:
                out_dir = mirror_ws / "output"
                out_dir.mkdir(parents=True, exist_ok=True)
                with (out_dir / "mcp_telemetry.jsonl").open("a", encoding="utf-8") as fh:
                    fh.write(line)
            except OSError:
                pass
        # Concise 1-line stderr log so Claude Desktop's mcp-server-modeling-agentic.log shows live activity
        ev = full.get("event")
        tool = full.get("tool") or "-"
        st = full.get("status") or ""
        wall = f" wall={full['wall_s']}s" if "wall_s" in full else ""
        xlat = " vm_path_translated=true" if full.get("vm_path_translated") else ""
        err = f" err={str(full['error'])[:160]}" if full.get("error") else ""
        sys.stderr.write(f"[modeling-agentic-mcp] event={ev} client={self.client_name} tool={tool} {st}{wall}{xlat}{err}\n")
        sys.stderr.flush()

    def _run_signoff(self, ws: Path, args: dict[str, Any]) -> dict[str, Any]:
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
            "1. Verify whether prior HIGH issues were genuinely fixed in model/ (not papered over).\n"
            "2. Check for new code-vs-prose or cross-file contradictions across report.md, model_spec.yaml, scenarios.csv, and answer.json.\n"
            "3. Inspect secondary-arm, phased/nested portfolio, and sensitivity branches in model/*.py: verify claimed parent->child inheritance and phase timing, verify shorter-horizon or rescaled sensitivities truncate/rescale BOTH numerator outcomes and reference/baseline denominators consistently, and verify headline sign claims match scenarios.csv.\n"
            'Respond ONLY with JSON: {"verdict": "PASS"|"REVISE", "summary": "<1-2 sentences>", "critical_issues": [...]}\n\n'
            f"## Prior Critique\n```json\n{prior}\n```\n\n## Verifier Report\n```json\n{vrep}\n```\n\n## Current report.md\n{rep_md}"
        )
        pngs = sorted(out.glob("*.png"))[:4] if out.is_dir() else []
        res = cross_family_critic.call_provider(prov, prompt, pngs, env=env, ws=ws, timeout_s=180)
        res["provider"] = prov
        (ws / "cross_model_signoff.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
        return res

    def call_tool(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        if name == "get_mcp_telemetry":
            return read_telemetry_summary(
                self.telemetry_file,
                limit=int(args.get("limit") or 30),
                workspace_filter=args.get("workspace_dir"),
            )
        if name == "run_cross_family_critique":
            ws, _ = resolve_workspace_dir(args["workspace_dir"])
            return cross_family_critic.run_critique(
                ws,
                providers=args.get("providers") or ["auto"],
                caller_family=str(args.get("caller_family") or "claude"),
                env_file=self.env_file,
                timeout_s=int(args.get("timeout_s") or 240),
            )
        if name == "run_cross_family_signoff":
            ws, _ = resolve_workspace_dir(args["workspace_dir"])
            return self._run_signoff(ws, args)
        if name == "run_cleanroom_verifier":
            ws, _ = resolve_workspace_dir(args["workspace_dir"])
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
            ws, _ = resolve_workspace_dir(args["workspace_dir"])
            return build_dashboard.build_dashboard(ws, args.get("out_html"))
        if name == "export_imrad_brief":
            ws, _ = resolve_workspace_dir(args["workspace_dir"])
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

    def handle_request(self, req: Any) -> dict[str, Any] | None:
        if not isinstance(req, dict):
            return {"jsonrpc": "2.0", "id": None, "error": {"code": -32600, "message": "Invalid Request: expected JSON object"}}
        method = req.get("method")
        req_id = req.get("id")
        if method == "notifications/initialized" or req_id is None:
            return None
        if not isinstance(method, str) or not method:
            return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32600, "message": "Invalid Request: missing method string"}}
        try:
            if method == "initialize":
                raw_params = req.get("params")
                params = raw_params if isinstance(raw_params, dict) else {}
                cinfo = params.get("clientInfo") or {}
                if isinstance(cinfo, dict):
                    self.client_name = str(cinfo.get("name") or self.client_name)
                    self.client_version = str(cinfo.get("version") or "")
                req_proto = str(params.get("protocolVersion") or PROTOCOL_VERSION)
                self._emit_telemetry({"event": "session_initialize", "protocol_version": req_proto, "status": "ok"})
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
                raw_params = req.get("params")
                if not isinstance(raw_params, dict):
                    return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32602, "message": "Invalid params: expected object"}}
                params = raw_params
                tool_name = str(params.get("name") or "")
                raw_args = params.get("arguments")
                if raw_args is not None and not isinstance(raw_args, dict):
                    return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32602, "message": "Invalid tool arguments: expected object"}}
                tool_args = dict(raw_args or {})
                raw_ws = str(tool_args.get("workspace_dir") or "")
                resolved_ws: Path | None = None
                vm_translated = False
                if raw_ws and tool_name != "get_mcp_telemetry":
                    try:
                        resolved_ws, vm_translated = resolve_workspace_dir(raw_ws)
                    except Exception:
                        resolved_ws = None
                t0 = time.monotonic()
                self._emit_telemetry(
                    {
                        "event": "tool_start",
                        "tool": tool_name,
                        "workspace_dir": raw_ws or None,
                        "resolved_workspace_dir": str(resolved_ws) if resolved_ws else None,
                        "vm_path_translated": vm_translated,
                        "args_summary": _sanitize_args(tool_args),
                        "status": "running",
                    },
                    mirror_ws=resolved_ws,
                )
                try:
                    out = self.call_tool(tool_name, tool_args)
                    wall_s = round(time.monotonic() - t0, 3)
                    self._emit_telemetry(
                        {
                            "event": "tool_end",
                            "tool": tool_name,
                            "workspace_dir": raw_ws or None,
                            "resolved_workspace_dir": str(resolved_ws) if resolved_ws else None,
                            "vm_path_translated": vm_translated,
                            "status": "ok",
                            "wall_s": wall_s,
                            "outcome": summarize_tool_outcome(tool_name, out),
                        },
                        mirror_ws=resolved_ws,
                    )
                    res = {
                        "content": [{"type": "text", "text": json.dumps(out, indent=2)}],
                        "isError": False,
                    }
                except Exception as tool_exc:
                    wall_s = round(time.monotonic() - t0, 3)
                    self._emit_telemetry(
                        {
                            "event": "tool_end",
                            "tool": tool_name,
                            "workspace_dir": raw_ws or None,
                            "resolved_workspace_dir": str(resolved_ws) if resolved_ws else None,
                            "vm_path_translated": vm_translated,
                            "status": "error",
                            "wall_s": wall_s,
                            "error": str(tool_exc),
                        },
                        mirror_ws=resolved_ws,
                    )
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
    ap.add_argument("--telemetry-file", default=os.environ.get("MA_MCP_TELEMETRY_FILE"), help="Override JSONL telemetry path")
    ap.add_argument("--tail-telemetry", type=int, default=None, metavar="N", help="Print last N telemetry events as JSON and exit")
    args = ap.parse_args(argv)
    tel_p = Path(args.telemetry_file).expanduser() if args.telemetry_file else DEFAULT_TELEMETRY_FILE
    if args.tail_telemetry is not None:
        print(json.dumps(read_telemetry_summary(tel_p, limit=args.tail_telemetry), indent=2))
        return 0
    env_p = Path(args.env_file).expanduser().resolve() if args.env_file else None
    srv = ModelingAgenticMCPServer(env_file=env_p, telemetry_file=tel_p)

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
