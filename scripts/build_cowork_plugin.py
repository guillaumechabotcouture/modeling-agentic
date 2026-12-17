#!/usr/bin/env python3
"""Build distributable Claude Desktop Cowork plugin packages (.plugin, .zip, and unpacked dir).

Syncs the live `v3/` scientific library (`v3/lib/`, `v3/verifier.py`, `v3/publish.py`) directly
into `skills/policy-modeling/scripts/v3/` at build time so there is ZERO code duplication.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import zipfile
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
PLUGIN_SRC = REPO_ROOT / "cowork-plugin"
V3_SRC = REPO_ROOT / "v3"


def _copy_py_tree(src: Path, dst: Path) -> int:
    n = 0
    dst.mkdir(parents=True, exist_ok=True)
    for p in sorted(src.rglob("*.py")):
        if "__pycache__" in p.parts or p.is_symlink():
            continue
        rel = p.relative_to(src)
        target = dst / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, target)
        n += 1
    return n


def build_plugin(out_dir: str | Path | None = None, *, include_mcp_bridge: bool = True) -> dict[str, Any]:
    dist = Path(out_dir).resolve() if out_dir else (REPO_ROOT / "dist")
    dist.mkdir(parents=True, exist_ok=True)
    # Remove legacy unpacked directory if present so the marketplace root stays spotless
    legacy_unpacked = dist / "modeling-agentic-cowork"
    if legacy_unpacked.exists():
        shutil.rmtree(legacy_unpacked)

    unpacked = dist / "plugins" / "modeling-agentic"
    if unpacked.exists():
        shutil.rmtree(unpacked)

    # 1. Copy plugin manifest, commands, agents, skill, references, scripts
    def _ignore(directory: str, names: list[str]) -> set[str]:
        skip = {"__pycache__", ".DS_Store"}
        if not include_mcp_bridge and Path(directory).resolve() == PLUGIN_SRC.resolve():
            skip.add("mcp_bridge")
        return {nm for nm in names if nm in skip or nm.endswith(".pyc")}

    shutil.copytree(PLUGIN_SRC, unpacked, ignore=_ignore)
    lic = REPO_ROOT / "LICENSE"
    if lic.is_file():
        shutil.copy2(lic, unpacked / "LICENSE")

    # 2. Bundle live v3 scientific exoskeleton cleanly inside skills/policy-modeling/scripts/v3/
    pmeta = json.loads((unpacked / ".claude-plugin" / "plugin.json").read_text(encoding="utf-8"))
    v3_dst = unpacked / "skills" / "policy-modeling" / "scripts" / "v3"
    v3_dst.mkdir(parents=True, exist_ok=True)
    (v3_dst / "__init__.py").write_text(
        f'"""Bundled modeling-agentic v3 pure-Python exoskeleton for Claude Cowork."""\n__version__ = {pmeta["version"]!r}\n',
        encoding="utf-8",
    )
    n_lib = _copy_py_tree(V3_SRC / "lib", v3_dst / "lib")
    if (V3_SRC / "_verifier").is_dir():
        _copy_py_tree(V3_SRC / "_verifier", v3_dst / "_verifier")
    if (V3_SRC / "adapters" / "_proc.py").is_file():
        (v3_dst / "adapters").mkdir(parents=True, exist_ok=True)
        (v3_dst / "adapters" / "__init__.py").write_text(
            '"""Minimal bundled process-cleanup helpers for Cowork verifier."""\n',
            encoding="utf-8",
        )
        shutil.copy2(V3_SRC / "adapters" / "_proc.py", v3_dst / "adapters" / "_proc.py")
    for core_mod in ("_contract_utils.py", "verifier.py", "publish.py", "brief_format.py", "holdout_seal.py", "claim_review.py", "handoff.py", "snapshots.py"):
        shutil.copy2(V3_SRC / core_mod, v3_dst / core_mod)

    # 3. Write local Claude marketplace manifest so `claude plugin marketplace add <dist>` works cleanly
    mp_dir = dist / ".claude-plugin"
    mp_dir.mkdir(parents=True, exist_ok=True)
    marketplace = {
        "name": "modeling-agentic",
        "description": "Local marketplace for the modeling-agentic v3 quantitative policy modeling Cowork plugin.",
        "owner": {"name": "modeling-agentic"},
        "plugins": [
            {
                "name": pmeta["name"],
                "source": "./plugins/modeling-agentic",
                "version": pmeta["version"],
                "category": "science",
                "description": pmeta["description"],
            }
        ],
    }
    (mp_dir / "marketplace.json").write_text(json.dumps(marketplace, indent=2) + "\n", encoding="utf-8")

    # 4. Package identical deterministic .plugin and .zip archives + standalone skill .zip
    plugin_file = dist / "modeling-agentic.plugin"
    zip_file = dist / "modeling-agentic-cowork.zip"
    skill_zip = dist / "policy-modeling-skill.zip"
    all_files = sorted(p for p in unpacked.rglob("*") if p.is_file())
    with zipfile.ZipFile(plugin_file, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in all_files:
            arcname = str(p.relative_to(unpacked)).replace("\\", "/")
            zf.write(p, arcname=arcname)
    shutil.copy2(plugin_file, zip_file)

    skill_root = unpacked / "skills" / "policy-modeling"
    with zipfile.ZipFile(skill_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(f for f in skill_root.rglob("*") if f.is_file()):
            arcname = "policy-modeling/" + str(p.relative_to(skill_root)).replace("\\", "/")
            zf.write(p, arcname=arcname)

    sha = hashlib.sha256(plugin_file.read_bytes()).hexdigest()
    return {
        "marketplace_dir": str(dist),
        "unpacked_dir": str(unpacked),
        "plugin_file": str(plugin_file),
        "zip_file": str(zip_file),
        "skill_zip": str(skill_zip),
        "bytes": plugin_file.stat().st_size,
        "sha256": sha,
        "n_files": len(all_files),
        "n_v3_lib_modules": n_lib,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Package modeling-agentic Claude Desktop Cowork plugin")
    ap.add_argument("--out-dir", default=None, help="Output directory (default: repo dist/)")
    ap.add_argument("--no-mcp-bridge", action="store_true", help="Exclude host mcp_bridge/ directory from archive")
    args = ap.parse_args(argv)
    info = build_plugin(args.out_dir, include_mcp_bridge=not args.no_mcp_bridge)
    print(json.dumps(info, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
