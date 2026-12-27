"""Mechanical CI Architecture Gate for v6/: LOC cap, zero v3 imports, -O safety, zero domain literals."""
from __future__ import annotations

import ast
import re
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
V6_ROOT = REPO_ROOT / "v6"
MAX_FILES = 7
MAX_TOTAL_SLOC = 1550
MAX_PHYSICAL_LOC = 1750
MAX_LINE_LEN = 140
DOMAIN_LITERALS_RE = re.compile(
    r"\b(hiv|hcv|rsv|polio|malaria|dengue|measles|covid|tuberculosis|pertussis|typhoid|"
    r"nirsevimab|palivizumab|lenacapavir|rsvpref|bopv|pakistan|afghanistan|tanzania|south\s+africa)\b",
    re.I,
)


def test_v6_file_count_loc_line_width_and_zero_v3_imports() -> None:
    py_files = sorted(p for p in V6_ROOT.rglob("*.py") if "__pycache__" not in p.parts)
    assert 1 <= len(py_files) <= MAX_FILES, f"Expected <= {MAX_FILES} files in v6/, found {len(py_files)}: {py_files}"

    total_sloc = 0
    total_phys = 0
    long_lines: list[str] = []
    v3_imports: list[str] = []
    assert_nodes: list[str] = []
    domain_hits: list[str] = []

    for pf in py_files:
        src = pf.read_text(encoding="utf-8")
        lines = src.splitlines()
        total_phys += len(lines)
        total_sloc += sum(1 for ln in lines if ln.strip() and not ln.strip().startswith("#"))
        rel = pf.relative_to(REPO_ROOT).as_posix()
        for lineno, line in enumerate(lines, 1):
            if len(line) > MAX_LINE_LEN:
                long_lines.append(f"{rel}:{lineno} ({len(line)} chars)")
        if (m := DOMAIN_LITERALS_RE.search(src)):
            domain_hits.append(f"{rel}: {m.group(0)!r}")
        tree = ast.parse(src, filename=rel, feature_version=(3, 10))
        for node in ast.walk(tree):
            if isinstance(node, ast.Assert):
                assert_nodes.append(f"{rel}:{node.lineno}")
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name == "v3" or alias.name.startswith("v3."):
                        v3_imports.append(f"{rel}:{node.lineno} import {alias.name}")
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                if mod == "v3" or mod.startswith("v3."):
                    v3_imports.append(f"{rel}:{node.lineno} from {mod}")

    assert total_sloc <= MAX_TOTAL_SLOC, f"v6/ SLOC {total_sloc} exceeds hard cap {MAX_TOTAL_SLOC}"
    assert total_phys <= MAX_PHYSICAL_LOC, f"v6/ physical LOC {total_phys} exceeds hard cap {MAX_PHYSICAL_LOC}"
    assert not long_lines, f"Lines > {MAX_LINE_LEN} chars in v6/: {long_lines}"
    assert not v3_imports, f"Forbidden v3 imports in v6/: {v3_imports}"
    assert not assert_nodes, f"Production assert statements forbidden for -O safety in v6/: {assert_nodes}"
    assert not domain_hits, f"Domain literals forbidden in v6/: {domain_hits}"


def test_v6_python_dash_o_import_safe() -> None:
    cp = subprocess.run(
        [sys.executable, "-O", "-c", "import v6, v6.vault, v6.watchdog, v6.critic, v6.verify, v6.prompts, v6.run"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert cp.returncode == 0, f"python -O import failed: {cp.stderr}"
