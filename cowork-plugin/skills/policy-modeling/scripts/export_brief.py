#!/usr/bin/env python3
"""Stage 5 SHA-256 lock verification & IMRaD Markdown -> styled .docx publisher wrapper."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
for cand in (SCRIPT_DIR, SCRIPT_DIR.parents[3]):
    if (cand / "v3" / "publish.py").is_file() and str(cand) not in sys.path:
        sys.path.insert(0, str(cand))

from v3 import publish  # noqa: E402

LOCK_EXCLUDED_OUTPUTS = {
    "publication_brief.md",
    "publication_brief.docx",
    "governance_appendix.md",
    "interactive_dashboard.html",
    "study_status.json",
    "stage5_lock_hashes.json",
    "external_critic_packet.md",
    "mcp_telemetry.jsonl",
}


def compute_locked_hashes(ws: Path) -> dict[str, str]:
    """Hash all locked working files under model/, output/, data_collected/, and decision_contract.yaml.

    Symlinks inside locked trees are recorded with a distinct sentinel marker so replacing a file with a
    symlink (or mutating a symlinked deliverable) is always flagged instead of silently skipped.
    """
    hashes: dict[str, str] = {}
    dc = ws / "decision_contract.yaml"
    if dc.is_symlink():
        hashes["decision_contract.yaml"] = f"SYMLINK:{os.readlink(dc)}"
    elif dc.is_file():
        hashes["decision_contract.yaml"] = hashlib.sha256(dc.read_bytes()).hexdigest()
    for sub in ("model", "output", "data_collected"):
        base = ws / sub
        if base.is_symlink():
            hashes[sub] = f"SYMLINK:{os.readlink(base)}"
            continue
        if not base.is_dir():
            continue
        for p in sorted(base.rglob("*")):
            if "__pycache__" in p.parts:
                continue
            if sub == "output" and p.name in LOCK_EXCLUDED_OUTPUTS:
                continue
            rel = str(p.relative_to(ws)).replace("\\", "/")
            if p.is_symlink():
                hashes[rel] = f"SYMLINK:{os.readlink(p)}"
            elif p.is_file():
                hashes[rel] = hashlib.sha256(p.read_bytes()).hexdigest()
    return hashes


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Stage 5 SHA-256 lock & IMRaD .docx export helper")
    ap.add_argument("--workspace", default=".", help="Workspace directory")
    ap.add_argument("--snapshot-hashes", action="store_true", help="Record pre-Stage-5 SHA-256 hashes")
    ap.add_argument("--verify-lock", action="store_true", help="Verify zero locked working files mutated")
    ap.add_argument("--export-docx", action="store_true", help="Convert output/publication_brief.md to .docx")
    ap.add_argument("--md", default=None, help="Override input Markdown path")
    ap.add_argument("--out-docx", default=None, help="Override output .docx path")
    args = ap.parse_args(argv)

    ws = Path(args.workspace).resolve()
    out_dir = ws / "output"
    out_dir.mkdir(parents=True, exist_ok=True)
    lock_file = out_dir / "stage5_lock_hashes.json"
    result: dict[str, Any] = {"workspace": str(ws)}

    if args.snapshot_hashes:
        hashes = compute_locked_hashes(ws)
        lock_file.write_text(json.dumps(hashes, indent=2), encoding="utf-8")
        result["snapshot_files"] = len(hashes)
        result["lock_file"] = str(lock_file)

    if args.verify_lock:
        if not lock_file.is_file():
            result["lock_ok"] = False
            result["error"] = "stage5_lock_hashes.json not found; run --snapshot-hashes before Stage 5"
            print(json.dumps(result, indent=2))
            return 1
        pre = json.loads(lock_file.read_text(encoding="utf-8"))
        post = compute_locked_hashes(ws)
        mutated = sorted(k for k in set(pre) | set(post) if pre.get(k) != post.get(k))
        result["lock_ok"] = len(mutated) == 0
        result["mutated_files"] = mutated
        if mutated:
            print(json.dumps(result, indent=2))
            return 1

    if args.export_docx:
        md_p = Path(args.md).resolve() if args.md else (out_dir / "publication_brief.md")
        docx_p = Path(args.out_docx).resolve() if args.out_docx else (out_dir / "publication_brief.docx")
        if not md_p.is_file():
            result["docx_ok"] = False
            result["error"] = f"Markdown brief not found: {md_p}"
            print(json.dumps(result, indent=2))
            return 1
        try:
            stats = publish.convert_md_to_docx(md_p, docx_p)
            result["docx_ok"] = True
            result["docx_path"] = str(docx_p)
            result["docx_stats"] = stats
        except ImportError as exc:
            result["docx_ok"] = False
            result["docx_warning"] = str(exc)

    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
