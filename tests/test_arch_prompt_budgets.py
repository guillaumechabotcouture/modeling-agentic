"""Mechanical CI Gate 3: Prompt UTF-8 Byte, Line/Paragraph Width & Strict Zero-Orphan Gate (stdlib-only).

Enforces:
- Total exported prompt UTF-8 byte budget (`prompt_budgets.total_bytes`) with zero regression & auto-tightening.
- Per-prompt UTF-8 byte, max single-line byte width, and max paragraph byte width ratchets (auto-tightening
  whenever dropped by >= 5% AND >= 10 bytes).
- New prompt constants not in `architecture_ratchet.json` must obey strict new-prompt ceilings.
- Strict zero-orphan detection in `v3/prompts/templates.py`:
  - Discovers constants from BOTH `ast.Assign` and `ast.AnnAssign`.
  - Resolves prompt imports/aliases in live `v3/` modules outside `v3/prompts/` and requires ACTUAL
    runtime `ast.Load` usage (or literal `getattr(prompts_mod, "NAME")`), skipping dead `if False:` blocks.
    Unused imports (`from v3.prompts import X`), local assignments (`X = 12`), and docstrings do NOT pass.
"""
from __future__ import annotations

import ast
import json
from pathlib import Path
from typing import Any

import v3.prompts as prompts_pkg
from tests._arch_helpers import RATCHET_PATH, V3_ROOT, load_source_and_ast, needs_auto_tighten
from v3.prompts import templates

TEMPLATES_PATH = V3_ROOT / "prompts" / "templates.py"


def measure_prompt(text: str) -> dict[str, int]:
    raw_bytes = len(text.encode("utf-8"))
    max_line = max((len(ln.encode("utf-8")) for ln in text.splitlines()), default=0)
    paras = [p.strip() for p in text.split("\n\n") if p.strip()]
    max_para = max((len(p.encode("utf-8")) for p in paras), default=0)
    return {
        "bytes": raw_bytes,
        "max_line_bytes": max_line,
        "max_paragraph_bytes": max_para,
    }


def discover_template_uppercase_constants(tree: ast.Module, module_obj: Any | None = None) -> tuple[list[str], list[str]]:
    """Discover module-level uppercase string constants from both `ast.Assign` and `ast.AnnAssign`."""
    public_names: list[str] = []
    private_names: list[str] = []

    def _record(name: str, value_node: ast.AST | None) -> None:
        if not name.isupper():
            return
        if module_obj is not None:
            if not isinstance(getattr(module_obj, name, None), str):
                return
        elif value_node is None:
            return
        if name.startswith("_"):
            private_names.append(name)
        else:
            public_names.append(name)

    for node in tree.body:
        if isinstance(node, ast.Assign):
            for tgt in node.targets:
                if isinstance(tgt, ast.Name):
                    _record(tgt.id, node.value)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            _record(node.target.id, node.value)
    return sorted(set(public_names)), sorted(set(private_names))


def find_live_prompt_loads_in_tree(tree: ast.Module) -> set[str]:
    """Resolve imports/aliases of `v3.prompts[.templates]` and return prompt names with actual `ast.Load` usage."""
    imported_prompt_alias: dict[str, str] = {}  # local_name -> canonical prompt name
    prompt_mod_aliases: set[str] = set()        # local alias bound to v3.prompts or v3.prompts.templates
    v3_root_aliases: set[str] = set()           # local alias bound to v3
    used: set[str] = set()

    def _collect_imports(node: ast.AST) -> None:
        if isinstance(node, ast.If) and isinstance(node.test, ast.Constant) and node.test.value is False:
            for ch in node.orelse:
                _collect_imports(ch)
            return
        if isinstance(node, ast.Import):
            for a in node.names:
                asname = a.asname or a.name.split(".")[0]
                if a.name == "v3":
                    v3_root_aliases.add(asname)
                elif a.name in ("v3.prompts", "v3.prompts.templates"):
                    if a.asname:
                        prompt_mod_aliases.add(a.asname)
                    else:
                        v3_root_aliases.add("v3")
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if mod == "v3":
                for a in node.names:
                    if a.name == "prompts":
                        prompt_mod_aliases.add(a.asname or a.name)
            elif mod in ("v3.prompts", "v3.prompts.templates"):
                for a in node.names:
                    if a.name == "templates":
                        prompt_mod_aliases.add(a.asname or a.name)
                    elif a.name != "*":
                        imported_prompt_alias[a.asname or a.name] = a.name
        for ch in ast.iter_child_nodes(node):
            _collect_imports(ch)

    _collect_imports(tree)

    def _is_prompts_mod_expr(expr: ast.AST) -> bool:
        if isinstance(expr, ast.Name) and isinstance(expr.ctx, ast.Load) and expr.id in prompt_mod_aliases:
            return True
        if isinstance(expr, ast.Attribute) and isinstance(expr.ctx, ast.Load):
            if expr.attr == "prompts" and isinstance(expr.value, ast.Name) and expr.value.id in v3_root_aliases:
                return True
            if expr.attr == "templates" and _is_prompts_mod_expr(expr.value):
                return True
        return False

    def _walk_loads(node: ast.AST) -> None:
        if isinstance(node, ast.If) and isinstance(node.test, ast.Constant) and node.test.value is False:
            for ch in node.orelse:
                _walk_loads(ch)
            return
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
            if node.id in imported_prompt_alias:
                used.add(imported_prompt_alias[node.id])
        elif isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Load):
            if _is_prompts_mod_expr(node.value):
                used.add(node.attr)
        elif isinstance(node, ast.Call):
            if (
                isinstance(node.func, ast.Name)
                and isinstance(node.func.ctx, ast.Load)
                and node.func.id == "getattr"
                and len(node.args) >= 2
                and _is_prompts_mod_expr(node.args[0])
                and isinstance(node.args[1], ast.Constant)
                and isinstance(node.args[1].value, str)
            ):
                used.add(node.args[1].value)
        for ch in ast.iter_child_nodes(node):
            _walk_loads(ch)

    _walk_loads(tree)
    return used


def _live_v3_prompt_loads() -> set[str]:
    used: set[str] = set()
    for py_path in V3_ROOT.rglob("*.py"):
        if "prompts" in py_path.relative_to(V3_ROOT).parts:
            continue
        _, tree = load_source_and_ast(py_path)
        used.update(find_live_prompt_loads_in_tree(tree))
    return used


def test_zero_orphaned_prompt_constants() -> None:
    _, tpl_tree = load_source_and_ast(TEMPLATES_PATH)
    public_names, private_names = discover_template_uppercase_constants(tpl_tree, templates)
    exported = set(prompts_pkg.__all__)
    live_loads = _live_v3_prompt_loads()

    unexported = sorted(set(public_names) - exported)
    assert not unexported, f"Public prompt constant(s) missing from v3/prompts/__init__.__all__: {unexported}"

    missing_defs = sorted(exported - set(public_names))
    assert not missing_defs, f"Exported symbol(s) in v3/prompts/__init__.__all__ not string constants in templates.py: {missing_defs}"

    orphans = sorted(name for name in public_names if name not in live_loads)
    assert not orphans, f"Orphaned prompt constant(s) lacking live runtime ast.Load in v3/: {orphans}"

    if private_names:
        load_refs = {
            node.id for node in ast.walk(tpl_tree)
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load)
        }
        priv_orphans = sorted(name for name in private_names if name not in load_refs)
        assert not priv_orphans, f"Unused private prompt constant(s) in templates.py: {priv_orphans}"


def test_prompt_utf8_byte_and_width_ratchets() -> None:
    ratchet = json.loads(RATCHET_PATH.read_text(encoding="utf-8"))
    pb: dict[str, Any] = ratchet["prompt_budgets"]
    total_budget: int = int(pb["total_bytes"])
    new_ceilings: dict[str, int] = pb["new_prompt_ceilings"]
    prompt_ratchet: dict[str, dict[str, int]] = pb["prompts"]

    _, tpl_tree = load_source_and_ast(TEMPLATES_PATH)
    public_names, _ = discover_template_uppercase_constants(tpl_tree, templates)
    regressions: list[str] = []
    tightenings: list[str] = []
    total_bytes = 0

    for name in public_names:
        metrics = measure_prompt(getattr(templates, name))
        total_bytes += metrics["bytes"]
        if name in prompt_ratchet:
            budgets = prompt_ratchet[name]
            for key in ("bytes", "max_line_bytes", "max_paragraph_bytes"):
                act_v, bud_v = metrics[key], int(budgets[key])
                if act_v > bud_v:
                    regressions.append(f"{name}.{key}={act_v} > ratchet {bud_v} (+{act_v - bud_v})")
                elif needs_auto_tighten(act_v, bud_v):
                    tightenings.append(
                        f"{name}.{key} dropped {bud_v} -> {act_v} (-{bud_v - act_v}); "
                        f"lower tests/architecture_ratchet.json"
                    )
        else:
            for key, ceil_v in new_ceilings.items():
                if metrics[key] > int(ceil_v):
                    regressions.append(f"{name} (new prompt).{key}={metrics[key]} > ceiling {ceil_v}")

    for stale in sorted(set(prompt_ratchet) - set(public_names)):
        tightenings.append(f"{stale}: deleted prompt still in architecture_ratchet.json; remove entry")

    if total_bytes > total_budget:
        regressions.append(f"prompt_budgets.total_bytes={total_bytes} > ratchet {total_budget} (+{total_bytes - total_budget})")
    elif needs_auto_tighten(total_bytes, total_budget):
        tightenings.append(
            f"prompt_budgets.total_bytes dropped {total_budget} -> {total_bytes} (-{total_budget - total_bytes}); "
            f"lower tests/architecture_ratchet.json"
        )

    assert not regressions, "Prompt budget regressions:\n  - " + "\n  - ".join(regressions)
    assert not tightenings, "Prompt budget auto-tighten required:\n  - " + "\n  - ".join(tightenings)


def test_prompt_budget_utf8_and_strict_orphan_self_checks() -> None:
    sample = "Header — αβγ\n\nParagraph two."
    m = measure_prompt(sample)
    assert m["bytes"] == len(sample.encode("utf-8")) > len(sample)
    assert m["max_line_bytes"] == len("Header — αβγ".encode("utf-8"))
    assert m["max_paragraph_bytes"] == len("Header — αβγ".encode("utf-8"))

    # P1.12: AnnAssign discovered; unused import, local assign, `if False:`, and docstrings do NOT satisfy orphan check
    ann_tree = ast.parse('NEW_PROMPT: str = "hello"\n_HELPER: str = "x"\n')
    pub, priv = discover_template_uppercase_constants(ann_tree)
    assert pub == ["NEW_PROMPT"] and priv == ["_HELPER"]

    fake_unused = ast.parse('from v3.prompts import XYZ\n"""XYZ"""\n')
    assert "XYZ" not in find_live_prompt_loads_in_tree(fake_unused)

    fake_assign = ast.parse("XYZ = 12\nprint(XYZ)\n")
    assert "XYZ" not in find_live_prompt_loads_in_tree(fake_assign)

    fake_dead_if = ast.parse("from v3.prompts import XYZ\nif False:\n    print(XYZ)\n")
    assert "XYZ" not in find_live_prompt_loads_in_tree(fake_dead_if)

    real_alias = ast.parse("from v3.prompts import XYZ as P\nprint(P)\n")
    assert "XYZ" in find_live_prompt_loads_in_tree(real_alias)

    real_getattr = ast.parse("from v3 import prompts as pm\ngetattr(pm, 'XYZ')\n")
    assert "XYZ" in find_live_prompt_loads_in_tree(real_getattr)
