"""Mechanical CI Gate 2: 7-Layer Import DAG & Full-Graph + Residual Tarjan SCC Detection (stdlib-only).

Walks ALL `v3/**/*.py` modules via cached AST (zero raw-text prefilter, catching top-level imports,
lazy function-body imports, weird-whitespace relative imports, and literal `importlib.import_module("v3...")`):
  L0: primitives       (`v3`, `v3._contract_utils`, `v3.error_codes`, `v3.schema`, `v3.decide`)
  L1: lib & eval core  (`v3.lib`, `v3.lib.*`, `v3.host_data`, `v3.posterior_io`, `v3.posterior_audit`, `v3.eval_protocol`, `v3.host_cea`, `v3.host_scoring`)
  L2: runtime_services (`v3.adapters.*`, `v3.prompts.*`, `v3.holdout_seal`, `v3.host_brief`, `v3.host_cleanroom`, `v3.host_ledger`, `v3.host_runner`)
  L3: verification     (`v3._verifier.*`, `v3.verifier`)
  L4: review_and_state (`v3.snapshots`, `v3.claim_review`, `v3.brief_format`, `v3.brief_assessment`, `v3.publish`, `v3.handoff`, `v3.v5_spec`)
  L5: orchestration    (`v3.consortium`, `v3.orchestrator`, `v3.v5_workflow`, `v3.v5_stage1`, `v3.v5_dmb_export`)
  L6: entrypoints_obs  (`v3.cli`, `v3.v5_cli`, `v3.harbor_agent`, `v3._dashboard.*`, `v3.calibration_dashboard`)

Rules:
1. Full-graph Tarjan SCC check against `dag_baseline_sccs` & `dag_baseline_cyclic_edges`:
   - ZERO new SCCs, ZERO enlarged SCCs, and ZERO new cyclic edges (even via grandfathered debt edges!).
   - Auto-tightens as baseline SCCs shrink or break.
2. Zero new upward layer inversions (`layer(src) < layer(dst)`) outside `dag_debt_edges`.
3. Residual graph (`all_edges - dag_debt_edges`) MUST have ZERO cycles (Tarjan SCC of size > 1).
4. Auto-tightening on `dag_debt_edges`: every `[src, dst]` must still exist AND still be an inversion or cycle-breaker.
"""
from __future__ import annotations

import ast
import json
from collections import defaultdict
from pathlib import Path

from tests._arch_helpers import RATCHET_PATH, V3_ROOT, load_source_and_ast


def module_layer(mod: str) -> int:
    if mod in ("v3", "v3._contract_utils", "v3.error_codes", "v3.schema", "v3.decide"):
        return 0
    if (
        mod == "v3.lib"
        or mod.startswith("v3.lib.")
        or mod in (
            "v3.count_fit", "v3.host_data", "v3.posterior_io", "v3.posterior_audit", "v3.eval_protocol",
            "v3.host_cea", "v3.host_confront", "v3.host_scoring",
        )
    ):
        return 1
    if (
        mod in ("v3.adapters", "v3.prompts", "v3.holdout_seal", "v3.host_brief", "v3.host_cleanroom", "v3.host_ledger", "v3.host_runner")
        or mod.startswith(("v3.adapters.", "v3.prompts."))
    ):
        return 2
    if mod in ("v3._verifier", "v3.verifier") or mod.startswith("v3._verifier."):
        return 3
    if mod in (
        "v3.snapshots",
        "v3.claim_review",
        "v3.brief_format",
        "v3.brief_assessment",
        "v3.publish",
        "v3.handoff",
        "v3.v5_spec",
    ):
        return 4
    if mod in ("v3.consortium", "v3.orchestrator", "v3.v5_workflow", "v3.v5_stage1", "v3.v5_dmb_export"):
        return 5
    if (
        mod in ("v3.cli", "v3.v5_cli", "v3.harbor_agent", "v3.calibration_dashboard", "v3._dashboard")
        or mod.startswith("v3._dashboard.")
    ):
        return 6
    raise AssertionError(
        f"Module '{mod}' has no assigned layer in 7-layer DAG (L0..L6); register it explicitly in test_arch_dag.py"
    )


def discover_v3_modules(root: Path = V3_ROOT) -> dict[str, Path]:
    mods: dict[str, Path] = {}
    for py_path in sorted(root.rglob("*.py")):
        parts = py_path.relative_to(root.parent).with_suffix("").parts
        mod = ".".join(parts[:-1]) if parts[-1] == "__init__" else ".".join(parts)
        mods[mod] = py_path
    return mods


def _resolve_target(candidate: str, known_mods: set[str]) -> str | None:
    if candidate in known_mods:
        return candidate
    cur = candidate
    while "." in cur:
        cur = cur.rsplit(".", 1)[0]
        if cur in known_mods:
            return cur
    return None


def _extract_dynamic_import_target(node: ast.Call, pkg: str) -> str | None:
    fn = node.func
    is_im = (
        (isinstance(fn, ast.Name) and fn.id == "import_module")
        or (isinstance(fn, ast.Attribute) and fn.attr == "import_module")
    )
    if not is_im:
        return None
    raw_name: str | None = None
    if node.args and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str):
        raw_name = node.args[0].value.strip()
    else:
        for kw in node.keywords:
            if kw.arg == "name" and isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, str):
                raw_name = kw.value.value.strip()
                break
    if not raw_name:
        return None
    if raw_name.startswith("."):
        dots = len(raw_name) - len(raw_name.lstrip("."))
        tail = raw_name[dots:]
        parts = pkg.split(".")
        base_parts = parts[: max(0, len(parts) - (dots - 1))]
        return ".".join(base_parts) + (f".{tail}" if tail else "")
    return raw_name


def extract_import_edges(mods: dict[str, Path]) -> dict[str, set[str]]:
    """Extract ALL `v3` internal import edges from cached AST (no text prefilter; includes literal import_module)."""
    known = set(mods)
    edges: dict[str, set[str]] = defaultdict(set)
    for mod, py_path in sorted(mods.items()):
        _, tree = load_source_and_ast(py_path)
        pkg = mod if py_path.name == "__init__.py" else mod.rsplit(".", 1)[0]
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name == "v3" or alias.name.startswith("v3."):
                        tgt = _resolve_target(alias.name, known)
                        if tgt and tgt != mod:
                            edges[mod].add(tgt)
            elif isinstance(node, ast.ImportFrom):
                if node.level > 0:
                    parts = pkg.split(".")
                    base_parts = parts[: len(parts) - (node.level - 1)]
                    base = ".".join(base_parts) + (f".{node.module}" if node.module else "")
                else:
                    base = node.module or ""
                if not (base == "v3" or base.startswith("v3.")):
                    continue
                for alias in node.names:
                    cand = f"{base}.{alias.name}" if alias.name != "*" else base
                    tgt = _resolve_target(cand, known) or _resolve_target(base, known)
                    if tgt and tgt != mod:
                        edges[mod].add(tgt)
            elif isinstance(node, ast.Call):
                dyn = _extract_dynamic_import_target(node, pkg)
                if dyn and (dyn == "v3" or dyn.startswith("v3.")):
                    tgt = _resolve_target(dyn, known)
                    if tgt and tgt != mod:
                        edges[mod].add(tgt)
    return edges


def tarjan_sccs(nodes: set[str], edges: dict[str, set[str]]) -> list[list[str]]:
    """Return all strongly connected components of size > 1 (cycles)."""
    index_counter = [0]
    stack: list[str] = []
    lowlink: dict[str, int] = {}
    index: dict[str, int] = {}
    on_stack: set[str] = set()
    sccs: list[list[str]] = []

    def strongconnect(v: str) -> None:
        index[v] = lowlink[v] = index_counter[0]
        index_counter[0] += 1
        stack.append(v)
        on_stack.add(v)
        for w in sorted(edges.get(v, ())):
            if w not in index:
                strongconnect(w)
                lowlink[v] = min(lowlink[v], lowlink[w])
            elif w in on_stack:
                lowlink[v] = min(lowlink[v], index[w])
        if lowlink[v] == index[v]:
            comp: list[str] = []
            while True:
                w = stack.pop()
                on_stack.remove(w)
                comp.append(w)
                if w == v:
                    break
            if len(comp) > 1:
                sccs.append(sorted(comp))

    for node in sorted(nodes):
        if node not in index:
            strongconnect(node)
    return sorted(sccs)


def check_full_graph_cycles(
    all_nodes: set[str],
    all_edges_map: dict[str, set[str]],
    baseline_sccs: list[list[str]],
    baseline_cyclic_edges: set[tuple[str, str]],
) -> tuple[list[str], list[str]]:
    """Check full-graph Tarjan SCCs for new/enlarged cycles & newly cyclic edges (returns `(regressions, tightenings)`)."""
    actual_sccs = tarjan_sccs(all_nodes, all_edges_map)
    actual_cyclic_edges = {
        (u, v)
        for comp in actual_sccs
        for u in comp
        for v in all_edges_map.get(u, ())
        if v in comp
    }
    base_scc_sets = [set(c) for c in baseline_sccs]
    regressions: list[str] = []
    tightenings: list[str] = []

    for comp in actual_sccs:
        comp_s = set(comp)
        if not any(comp_s.issubset(bs) for bs in base_scc_sets):
            regressions.append(f"New or enlarged full-graph import cycle SCC: {comp}")
    for u, v in sorted(actual_cyclic_edges - baseline_cyclic_edges):
        regressions.append(f"New full-graph cyclic edge: {u} -> {v}")

    if actual_sccs != sorted(sorted(c) for c in baseline_sccs) and not regressions:
        tightenings.append(
            f"Full-graph SCCs shrank! Update dag_baseline_sccs in tests/architecture_ratchet.json to {actual_sccs}"
        )
    stale_cyc = sorted(baseline_cyclic_edges - actual_cyclic_edges)
    if stale_cyc and not regressions:
        tightenings.append(
            f"Cyclic edge(s) eliminated! Remove from dag_baseline_cyclic_edges: {stale_cyc}"
        )
    return regressions, tightenings


def test_v3_7_layer_dag_and_zero_new_cycles() -> None:
    mods = discover_v3_modules()
    all_nodes = set(mods)
    layers = {m: module_layer(m) for m in sorted(all_nodes)}
    all_edges_map = extract_import_edges(mods)
    all_edges = {(u, v) for u, vs in all_edges_map.items() for v in vs}

    ratchet = json.loads(RATCHET_PATH.read_text(encoding="utf-8"))
    raw_debt = ratchet["dag_debt_edges"]
    debt_edges = {(str(u), str(v)) for u, v in raw_debt}
    assert len(debt_edges) == len(raw_debt), "Duplicate entries in dag_debt_edges"

    baseline_sccs = [sorted(str(x) for x in c) for c in ratchet["dag_baseline_sccs"]]
    baseline_cyclic = {(str(u), str(v)) for u, v in ratchet["dag_baseline_cyclic_edges"]}

    # 1. FULL-GRAPH Tarjan SCC check (catches cycles traversing existing debt edges!)
    fg_reg, fg_tight = check_full_graph_cycles(all_nodes, all_edges_map, baseline_sccs, baseline_cyclic)
    assert not fg_reg, "Full-graph cycle regressions:\n  - " + "\n  - ".join(fg_reg)
    assert not fg_tight, "Full-graph SCC auto-tighten required:\n  - " + "\n  - ".join(fg_tight)

    # 2. Zero new upward layer inversions
    new_inversions = sorted(
        f"L{layers[u]} {u} -> L{layers[v]} {v}"
        for u, v in all_edges
        if layers[u] < layers[v] and (u, v) not in debt_edges
    )
    assert not new_inversions, "New upward layer inversions forbidden:\n  - " + "\n  - ".join(new_inversions)

    # 3. Residual graph (all_edges - debt_edges) MUST have ZERO cycles
    residual: dict[str, set[str]] = defaultdict(set)
    for u, v in all_edges:
        if (u, v) not in debt_edges:
            residual[u].add(v)
    new_sccs = tarjan_sccs(all_nodes, residual)
    assert not new_sccs, f"New residual import cycle(s) detected in v3/: {new_sccs}"

    # 4. Auto-tightening on debt_edges
    stale_debt: list[str] = []
    for u, v in sorted(debt_edges):
        if (u, v) not in all_edges:
            stale_debt.append(f"{u} -> {v} (import removed! Delete from dag_debt_edges in tests/architecture_ratchet.json)")
            continue
        if layers[u] >= layers[v]:
            trial = {k: set(vs) for k, vs in residual.items()}
            trial.setdefault(u, set()).add(v)
            if not tarjan_sccs(all_nodes, trial):
                stale_debt.append(
                    f"{u} -> {v} (cycle already broken! Delete from dag_debt_edges in tests/architecture_ratchet.json)"
                )
    assert not stale_debt, "Stale DAG debt edge(s) must be removed:\n  - " + "\n  - ".join(stale_debt)


def test_dag_gate_catches_debt_assisted_cycle_dynamic_and_weird_imports(tmp_path: Path) -> None:
    # P1.10: Dynamically pick ANY live upward debt edge `(src, dst)` and inject reverse edge `dst -> src` -> MUST FAIL!
    mods = discover_v3_modules()
    all_nodes = set(mods)
    edges_probe = {u: set(vs) for u, vs in extract_import_edges(mods).items()}
    ratchet = json.loads(RATCHET_PATH.read_text(encoding="utf-8"))
    upward_debt = [
        (u, v) for u, v in ratchet["dag_debt_edges"]
        if u in all_nodes and v in all_nodes and module_layer(u) < module_layer(v)
    ]
    if upward_debt:
        src_u, dst_v = upward_debt[0]
        edges_probe.setdefault(dst_v, set()).add(src_u)
    else:
        src_u, dst_v = "v3.orchestrator", "v3.cli"
        edges_probe.setdefault(src_u, set()).add(dst_v)
        edges_probe.setdefault(dst_v, set()).add(src_u)
    fg_reg, _ = check_full_graph_cycles(
        all_nodes,
        edges_probe,
        [sorted(c) for c in ratchet["dag_baseline_sccs"]],
        {(u, v) for u, v in ratchet["dag_baseline_cyclic_edges"]},
    )
    assert any(src_u in r and dst_v in r for r in fg_reg), fg_reg

    # P1.11: Weird-whitespace relative imports + literal importlib.import_module("v3...") are ALL detected
    pkg = tmp_path / "v3"
    sub = pkg / "sub"
    sub.mkdir(parents=True)
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (sub / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "a.py").write_text("import importlib\ndef f():\n    return importlib.import_module('v3.sub.c')\n", encoding="utf-8")
    (sub / "c.py").write_text("from  .. import a\n", encoding="utf-8")
    t_mods = discover_v3_modules(pkg)
    t_edges = extract_import_edges(t_mods)
    assert "v3.sub.c" in t_edges["v3.a"]
    assert "v3.a" in t_edges["v3.sub.c"]
    assert tarjan_sccs(set(t_mods), t_edges) == [["v3.a", "v3.sub.c"]]
