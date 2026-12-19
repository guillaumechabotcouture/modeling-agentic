"""Mechanical CI Gate 4: Zero Zombie Feature Flags, Liveness & Workspace Version-Sniffer Ratchet (stdlib-only).

Enforces:
1. Every boolean / toggle field on `V3Config` (`enable_*`, `disable_*`, `use_*`, `consolidate_*`,
   `default is False/True`, or boolean annotation) must be registered in ONE disjoint bucket:
   - `PERMANENT_CLI_TOGGLES`: verified via AST to be wired into `V3Config(...)` inside `v3/cli.py`.
   - `PERMANENT_PROGRAMMATIC_TOGGLES`: explicitly documented programmatic operational switches.
   - `EXPERIMENTAL_FLAG_EXPIRY`: internal rollout flags with `(major, minor)` expiry synced with
     `tests/architecture_ratchet.json["experimental_flag_expiry"]` (CI fails once `v3.__version__ >= expiry`
     and monotonicity prevents silently extending expiries).
2. Runtime liveness: EVERY registered `V3Config` toggle must have >= 1 live `ast.Attribute(ctx=Load)` read in `v3/`.
3. Zero new `_detect_workspace_v*` version-sniffers anywhere in `v3/`; existing sniffers auto-tighten as removed.
"""
from __future__ import annotations

import ast
import dataclasses
import json
import re
from pathlib import Path

import v3
from tests._arch_helpers import RATCHET_PATH, V3_ROOT, load_source_and_ast
from v3.orchestrator import V3Config

TOGGLE_PREFIXES: tuple[str, ...] = ("enable_", "disable_", "use_", "consolidate_")

PERMANENT_CLI_TOGGLES: frozenset[str] = frozenset({
    "consortium_boxloop",
    "enable_upfront_lab",
    "enable_holdout_seal",
    "enable_stage2a5_mech_gate",
    "export_docx",
    "prepared_intake",
})

PERMANENT_PROGRAMMATIC_TOGGLES: frozenset[str] = frozenset({
    "enforce_budget_caps",
    "allow_unreviewed_publish",
})

# Internal / transitional rollout flags with mandatory `(major, minor)` removal or graduation deadline.
EXPERIMENTAL_FLAG_EXPIRY: dict[str, tuple[int, int]] = {
    "enable_consortium_b_fallback": (4, 9),
    "enable_stage125_gate": (4, 9),
    "enable_stage5_cold_reader": (4, 9),
    "consolidate_stage2a5_repairs": (4, 9),
}


def parse_major_minor(version_str: str) -> tuple[int, int]:
    m = re.match(r"^\s*(\d+)\.(\d+)", str(version_str or ""))
    if not m:
        raise AssertionError(f"Unparseable v3.__version__: {version_str!r}")
    return int(m.group(1)), int(m.group(2))


def is_config_toggle_field(fld: dataclasses.Field[object]) -> bool:
    if fld.name.startswith(TOGGLE_PREFIXES):
        return True
    if fld.default is False or fld.default is True:
        return True
    ann = str(fld.type or "")
    return bool(re.search(r"\bbool\b", ann))


def find_expired_flags(version_str: str, expiry_map: dict[str, tuple[int, int]]) -> list[str]:
    cur_mm = parse_major_minor(version_str)
    return sorted(
        f"{name} (expired at {exp[0]}.{exp[1]}, current v3.__version__={version_str})"
        for name, exp in expiry_map.items()
        if cur_mm >= exp
    )


def _is_cfg_receiver(expr: ast.AST) -> bool:
    if isinstance(expr, ast.Name) and expr.id in ("cfg", "config"):
        return True
    if isinstance(expr, ast.Attribute) and expr.attr in ("cfg", "config"):
        return True
    return False


def find_live_config_attr_reads(root: Path = V3_ROOT) -> set[str]:
    """Return `V3Config` field names read via `cfg.<name>`, `*.cfg.<name>`, or `getattr(*.cfg, '<name>')` (excl. cli.py `args`)."""
    reads: set[str] = set()
    for py_path in sorted(root.rglob("*.py")):
        if py_path.name == "cli.py":
            continue
        _, tree = load_source_and_ast(py_path)
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Load) and _is_cfg_receiver(node.value):
                reads.add(node.attr)
            elif (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and isinstance(node.func.ctx, ast.Load)
                and node.func.id == "getattr"
                and len(node.args) >= 2
                and _is_cfg_receiver(node.args[0])
                and isinstance(node.args[1], ast.Constant)
                and isinstance(node.args[1].value, str)
            ):
                reads.add(node.args[1].value)
    return reads


def find_cli_wired_v3config_kwargs(cli_path: Path = V3_ROOT / "cli.py") -> set[str]:
    """Return keyword arg names passed to `V3Config(...)` inside `v3/cli.py`."""
    _, tree = load_source_and_ast(cli_path)
    wired: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            fn = node.func
            if (isinstance(fn, ast.Name) and fn.id == "V3Config") or (isinstance(fn, ast.Attribute) and fn.attr == "V3Config"):
                for kw in node.keywords:
                    if kw.arg:
                        wired.add(kw.arg)
    return wired


def discover_workspace_version_sniffers(root: Path = V3_ROOT) -> list[str]:
    found: list[str] = []
    for py_path in sorted(root.rglob("*.py")):
        rel = py_path.relative_to(root.parent).as_posix()
        _, tree = load_source_and_ast(py_path)
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("_detect_workspace_v"):
                found.append(f"{rel}:{node.name}")
    return sorted(found)


def test_v3_config_toggles_registered_live_wired_and_unexpired() -> None:
    buckets = (
        ("PERMANENT_CLI_TOGGLES", set(PERMANENT_CLI_TOGGLES)),
        ("PERMANENT_PROGRAMMATIC_TOGGLES", set(PERMANENT_PROGRAMMATIC_TOGGLES)),
        ("EXPERIMENTAL_FLAG_EXPIRY", set(EXPERIMENTAL_FLAG_EXPIRY)),
    )
    for i in range(len(buckets)):
        for j in range(i + 1, len(buckets)):
            ov = sorted(buckets[i][1] & buckets[j][1])
            assert not ov, f"Flag(s) in both {buckets[i][0]} and {buckets[j][0]}: {ov}"

    all_fields = {f.name: f for f in dataclasses.fields(V3Config)}
    toggle_fields = {name for name, fld in all_fields.items() if is_config_toggle_field(fld)}
    registered = PERMANENT_CLI_TOGGLES | PERMANENT_PROGRAMMATIC_TOGGLES | set(EXPERIMENTAL_FLAG_EXPIRY)

    unregistered = sorted(toggle_fields - registered)
    assert not unregistered, (
        "Unregistered V3Config toggle(s): register in PERMANENT_CLI_TOGGLES, "
        f"PERMANENT_PROGRAMMATIC_TOGGLES, or EXPERIMENTAL_FLAG_EXPIRY: {unregistered}"
    )

    stale = sorted(registered - toggle_fields)
    assert not stale, (
        "Stale toggle(s) removed from V3Config; delete from test_arch_no_zombie_features.py: "
        f"{stale}"
    )

    # P1.14: Verify every PERMANENT_CLI_TOGGLE is genuinely wired in v3/cli.py
    cli_wired = find_cli_wired_v3config_kwargs()
    unwired_cli = sorted(PERMANENT_CLI_TOGGLES - cli_wired)
    assert not unwired_cli, f"PERMANENT_CLI_TOGGLES not wired to V3Config(...) in v3/cli.py: {unwired_cli}"

    # P1.14: Verify every registered toggle has >= 1 live runtime attribute read in v3/
    live_reads = find_live_config_attr_reads()
    dead_toggles = sorted(registered - live_reads)
    assert not dead_toggles, f"Zombie V3Config toggle(s) with ZERO runtime reads in v3/: {dead_toggles}"

    # Sync EXPERIMENTAL_FLAG_EXPIRY with architecture_ratchet.json so monotonicity blocks silent expiry extensions
    ratchet = json.loads(RATCHET_PATH.read_text(encoding="utf-8"))
    ratchet_exp = {k: tuple(int(x) for x in v) for k, v in ratchet["experimental_flag_expiry"].items()}
    assert ratchet_exp == EXPERIMENTAL_FLAG_EXPIRY, (
        f"Keep tests/architecture_ratchet.json['experimental_flag_expiry'] in sync with EXPERIMENTAL_FLAG_EXPIRY: "
        f"{ratchet_exp} != {EXPERIMENTAL_FLAG_EXPIRY}"
    )

    expired = find_expired_flags(v3.__version__, EXPERIMENTAL_FLAG_EXPIRY)
    assert not expired, (
        "Expired experimental V3Config flag(s) must be deleted or explicitly promoted:\n  - "
        + "\n  - ".join(expired)
    )


def test_workspace_version_sniffer_ratchet() -> None:
    ratchet = json.loads(RATCHET_PATH.read_text(encoding="utf-8"))
    allowed = sorted(str(x) for x in ratchet["workspace_version_sniffers"])
    actual = discover_workspace_version_sniffers()

    new_sniffers = sorted(set(actual) - set(allowed))
    assert not new_sniffers, (
        "New _detect_workspace_v* version-sniffer(s) forbidden (use explicit schema markers instead): "
        f"{new_sniffers}"
    )

    removed_sniffers = sorted(set(allowed) - set(actual))
    assert not removed_sniffers, (
        "Removed _detect_workspace_v* sniffer(s)! Tighten workspace_version_sniffers in "
        f"tests/architecture_ratchet.json by deleting: {removed_sniffers}"
    )


def test_flag_expiry_and_liveness_self_checks(tmp_path: Path) -> None:
    assert find_expired_flags("4.8.0", {"flag_a": (4, 9)}) == []
    assert len(find_expired_flags("4.9.0", {"flag_a": (4, 9)})) == 1
    assert len(find_expired_flags("5.0.0", {"flag_a": (4, 9)})) == 1

    # Verify liveness helper catches dead flags AND ignores `cli.py` `args.<flag>` parsing
    pkg = tmp_path / "v3"
    pkg.mkdir()
    (pkg / "cli.py").write_text("def main(args):\n    return args.cli_only_dead_flag\n", encoding="utf-8")
    (pkg / "orch.py").write_text(
        "def f(self, orch):\n"
        "    return self.cfg.live_flag and getattr(orch.cfg, 'live_getattr_flag', True)\n",
        encoding="utf-8",
    )
    reads = find_live_config_attr_reads(pkg)
    assert "live_flag" in reads and "live_getattr_flag" in reads
    assert "cli_only_dead_flag" not in reads
