#!/usr/bin/env python3
"""Safe 1-command installer registering the modeling-agentic MCP server in Claude Desktop, Codex, or Claude Code."""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SERVER_PY = HERE / "server.py"


def _default_claude_desktop_cfg() -> Path:
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / "Claude" / "claude_desktop_config.json"
    if sys.platform == "win32":
        return Path.home() / "AppData" / "Roaming" / "Claude" / "claude_desktop_config.json"
    return Path.home() / ".config" / "Claude" / "claude_desktop_config.json"


def _default_path() -> str:
    parts = [
        str(Path.home() / ".local" / "bin"),
        "/opt/homebrew/bin",
        "/usr/local/bin",
        "/usr/bin",
        "/bin",
    ]
    return os.pathsep.join(dict.fromkeys(p for p in parts if p))


def _server_entry(python_bin: str, env_file: Path | None) -> dict[str, object]:
    args = [str(SERVER_PY)]
    if env_file is not None:
        args += ["--env-file", str(env_file.resolve())]
    return {"command": python_bin, "args": args, "env": {"PATH": _default_path()}}


def _install_json(cfg_path: Path, entry: dict[str, object], dry_run: bool) -> str:
    data: dict[str, object] = {}
    if cfg_path.is_file():
        data = json.loads(cfg_path.read_text(encoding="utf-8"))
    servers = dict(data.get("mcpServers") or {}) if isinstance(data.get("mcpServers"), dict) else {}
    servers["modeling-agentic"] = entry
    data["mcpServers"] = servers
    rendered = json.dumps(data, indent=2) + "\n"
    if not dry_run:
        cfg_path.parent.mkdir(parents=True, exist_ok=True)
        if cfg_path.is_file():
            shutil.copy2(cfg_path, cfg_path.with_suffix(cfg_path.suffix + ".bak"))
        cfg_path.write_text(rendered, encoding="utf-8")
    return rendered


def _install_codex_toml(cfg_path: Path, entry: dict[str, object], dry_run: bool) -> str:
    existing = cfg_path.read_text(encoding="utf-8") if cfg_path.is_file() else ""
    args_toml = ", ".join(json.dumps(a) for a in entry["args"])
    env_dict = entry.get("env") or {}
    env_line = ""
    if isinstance(env_dict, dict) and env_dict:
        pairs = ", ".join(f"{k} = {json.dumps(str(v))}" for k, v in env_dict.items())
        env_line = f"env = {{ {pairs} }}\n"
    block = (
        "[mcp_servers.modeling-agentic]\n"
        f'command = {json.dumps(entry["command"])}\n'
        f"args = [{args_toml}]\n"
        f"{env_line}"
    )
    pattern = re.compile(r"(?ms)^\[mcp_servers\.modeling-agentic\]\n.*?(?=^\[|\Z)")
    if pattern.search(existing):
        updated = pattern.sub(block + "\n", existing)
    else:
        sep = "\n" if (existing and not existing.endswith("\n")) else ""
        pad = "\n" if existing else ""
        updated = existing + sep + pad + block
    if not dry_run:
        cfg_path.parent.mkdir(parents=True, exist_ok=True)
        if cfg_path.is_file():
            shutil.copy2(cfg_path, cfg_path.with_suffix(cfg_path.suffix + ".bak"))
        cfg_path.write_text(updated, encoding="utf-8")
    return updated


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Register modeling-agentic stdio MCP server cleanly")
    ap.add_argument("--target", required=True, choices=("claude-desktop", "codex", "claude-code"))
    ap.add_argument("--python", default=sys.executable, help="Python interpreter with numpy/scipy/pyyaml installed")
    ap.add_argument("--env-file", default=None, help="Path to .env containing OPENAI_API_KEY / GEMINI_API_KEY / ANTHROPIC_API_KEY")
    ap.add_argument("--config-path", default=None, help="Override target config path")
    ap.add_argument("--dry-run", action="store_true", help="Print resulting config without writing")
    args = ap.parse_args(argv)

    env_p = Path(args.env_file).expanduser().resolve() if args.env_file else None
    py_abs = os.path.abspath(os.path.expanduser(args.python))
    entry = _server_entry(py_abs, env_p)

    if args.target == "claude-desktop":
        cfg = Path(args.config_path).expanduser() if args.config_path else _default_claude_desktop_cfg()
        out = _install_json(cfg, entry, args.dry_run)
    elif args.target == "claude-code":
        cfg = Path(args.config_path).expanduser() if args.config_path else (Path.cwd() / ".mcp.json")
        out = _install_json(cfg, entry, args.dry_run)
    else:
        cfg = Path(args.config_path).expanduser() if args.config_path else (Path.home() / ".codex" / "config.toml")
        out = _install_codex_toml(cfg, entry, args.dry_run)

    mode = "[DRY-RUN]" if args.dry_run else "[INSTALLED]"
    print(f"{mode} target={args.target} path={cfg}")
    if args.dry_run:
        print(out)
    else:
        print("Restart Claude Desktop (or Codex) to activate the 'modeling-agentic' MCP tools.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
