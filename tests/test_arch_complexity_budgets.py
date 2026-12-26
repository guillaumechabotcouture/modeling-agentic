"""Mechanical CI Gate 1: Three-Zone AST/Branch/CC/Line-Width Complexity Ratchet (stdlib-only).

Governs `v3/` under strict Three-Zone Governance:
- Zone A (control plane, verifier, prompts, adapters, CLI): every `v3/**/*.py` not in Zone B or Zone C.
  - New / clean Zone-A files must satisfy strict ceilings (`mod_ast <= 6500`, `mod_branches <= 350`,
    `max_fn_cc <= 25`, `max_fn_ast <= 450`, `max_fn_args <= 7`, `long_code_lines == 0`).
  - Grandfathered legacy Zone-A files in `tests/architecture_ratchet.json` cannot regress by even +1,
    and auto-tighten whenever any metric drops by >= 5% AND >= 10 units (or graduate once clean).
  - `zone_a_aggregate_ast` ratchets total Zone-A AST across all Zone-A files.
  - Lambdas (`ast.Lambda`) and comprehension generator loops (+ filters) count toward function CC/args.
  - Multiline strings strip ONLY their literal character spans (opening/closing boundary code is checked).
- Zone B (explicit `ZONE_B_SCIENTIFIC_ALLOWLIST` under `v3/lib/`): EXPLICITLY EXEMPT from aggregate LOC
  and per-function CC caps so scientific kernels (`de_mcmc_ensemble`, `tempered_smc_amis`, etc.) are never caged.
  Any NEW file added under `v3/lib/` outside `ZONE_B_SCIENTIFIC_ALLOWLIST` defaults to Zone A!
- Control-plane helpers (`CONTROL_HELPER_MODULES`, legacy non-scientific modules under `v3/lib/`):
  governed by a monotonic `control_helper_ratchet` + `control_helper_aggregate_ast` that cannot regress by +1
  and auto-tightens as code shrinks, closing the Zone-B smuggling loophole.
- Zone C (`v3/_dashboard/**/*.py`, `v3/calibration_dashboard.py`): leaf observability.
"""
from __future__ import annotations

import ast
import copy
import io
import json
import tokenize
from typing import Any

import pytest

from tests._arch_helpers import (
    RATCHET_PATH,
    REPO_ROOT,
    V3_ROOT,
    check_ratchet_monotonicity,
    load_git_ref_ratchet,
    load_source_and_ast,
    needs_auto_tighten,
    node_branch_delta,
)

REQUIRED_ZONE_A_MODULES = frozenset({
    "v3/_contract_utils.py",
    "v3/verifier.py",
    "v3/_verifier/calibration.py",
    "v3/_verifier/common.py",
    "v3/_verifier/contract.py",
    "v3/_verifier/policy.py",
    "v3/_verifier/repro.py",
    "v3/orchestrator.py",
    "v3/consortium.py",
    "v3/holdout_seal.py",
    "v3/snapshots.py",
    "v3/claim_review.py",
    "v3/brief_format.py",
    "v3/publish.py",
    "v3/handoff.py",
})

# Frozen legacy v4 Zone-A modules that already meet NEW_FILE_CEILINGS (enforced strictly against
# NEW_FILE_CEILINGS AND pinned per-file mod_ast ceilings, accounted under frozen_v4_aggregate_ast).
FROZEN_V4_CLEAN_MODULES: dict[str, int] = {
    "v3/handoff.py": 1256,
}

NEW_FILE_CEILINGS: dict[str, int] = {
    "mod_ast": 6500,
    "mod_branches": 350,
    "max_fn_cc": 25,
    "max_fn_ast": 450,
    "max_fn_args": 7,
    "long_code_lines": 0,
}

TRACKED_FILE_METRICS: tuple[str, ...] = (
    "mod_ast",
    "mod_branches",
    "max_fn_cc",
    "max_fn_ast",
    "max_fn_args",
    "long_code_lines",
)


ZONE_B_SCIENTIFIC_ALLOWLIST = frozenset({
    "v3/lib/__init__.py",
    "v3/lib/_fit/__init__.py",
    "v3/lib/_fit/calendar.py",
    "v3/lib/_fit/diagnostics.py",
    "v3/lib/_fit/provenance.py",
    "v3/lib/_fit/wape.py",
    "v3/lib/acquire.py",
    "v3/lib/acquire_cache.py",
    "v3/lib/acquire_figures.py",
    "v3/lib/acquire_scholarly.py",
    "v3/lib/acquire_sources.py",
    "v3/lib/artifacts.py",
    "v3/lib/bakeoff.py",
    "v3/lib/calib.py",
    "v3/lib/calib_samplers.py",
    "v3/lib/calib_ssm.py",
    "v3/lib/cea.py",
    "v3/lib/compute.py",
    "v3/lib/contracts.py",
    "v3/lib/ensemble.py",
    "v3/lib/fit_contract.py",
    "v3/lib/plots.py",
    "v3/lib/quickstart.py",
    "v3/lib/sbc.py",
})

CONTROL_HELPER_MODULES = frozenset({
    "v3/lib/dmb_format.py",
    "v3/lib/research_builder.py",
    "v3/lib/sprint_coordinator.py",
    "v3/lib/sprint_evaluator.py",
    "v3/lib/stage1_helpers.py",
    "v3/lib/v5_audit_helpers.py",
})


def zone_of(rel_posix: str) -> str:
    if rel_posix in ZONE_B_SCIENTIFIC_ALLOWLIST:
        return "B"
    if rel_posix in CONTROL_HELPER_MODULES:
        return "A_CTRL"
    if rel_posix.startswith("v3/_dashboard/") or rel_posix == "v3/calibration_dashboard.py":
        return "C"
    return "A"


def count_fn_args(fn: ast.FunctionDef | ast.AsyncFunctionDef | ast.Lambda, *, is_method: bool) -> int:
    args = fn.args
    pos = list(args.posonlyargs) + list(args.args)
    if is_method and pos and pos[0].arg in ("self", "cls"):
        pos = pos[1:]
    return len(pos) + len(args.kwonlyargs) + int(args.vararg is not None) + int(args.kwarg is not None)


def count_long_code_lines(src: str, *, limit: int = 140) -> int:
    """Count physical lines with > `limit` chars of code, stripping comments & exact multiline-string spans."""
    lines = src.splitlines()
    if not any(len(line) > limit for line in lines):
        return 0
    if '"""' not in src and "'''" not in src and "\\\n" not in src and "#" not in src:
        return sum(1 for line in lines if len(line) > limit and line.strip())

    # Track per-line excluded character column intervals [start_col, end_col) for comments,
    # multiline string literals, and Python 3.12+ multiline f-string text segments.
    exempt_full_lines: set[int] = set()
    excluded_spans: dict[int, list[tuple[int, int]]] = {}
    code_lines: set[int] = set()
    fstr_start_tok = getattr(tokenize, "FSTRING_START", None)
    fstr_mid_tok = getattr(tokenize, "FSTRING_MIDDLE", None)
    fstr_end_tok = getattr(tokenize, "FSTRING_END", None)
    fstr_stack: list[tuple[int, int, str, list[tuple[int, int, int, int]]]] = []

    for tok in tokenize.generate_tokens(io.StringIO(src).readline):
        s_ln, s_col = tok.start
        e_ln, e_col = tok.end
        if tok.type == tokenize.STRING and s_ln != e_ln:
            # Strip ONLY the literal's exact character span on opening/closing boundary lines;
            # exempt strictly interior lines of the multiline literal.
            excluded_spans.setdefault(s_ln, []).append((s_col, len(lines[s_ln - 1])))
            excluded_spans.setdefault(e_ln, []).append((0, e_col))
            for mid_ln in range(s_ln + 1, e_ln):
                exempt_full_lines.add(mid_ln)
        elif fstr_start_tok is not None and tok.type == fstr_start_tok:
            fstr_stack.append((s_ln, s_col, tok.string, []))
        elif fstr_mid_tok is not None and tok.type == fstr_mid_tok and fstr_stack:
            fstr_stack[-1][3].append((s_ln, s_col, e_ln, e_col))
        elif fstr_end_tok is not None and tok.type == fstr_end_tok and fstr_stack:
            fs_ln, fs_col, fs_open, mids = fstr_stack.pop()
            if e_ln > fs_ln:
                # Multiline f-string: exclude opening/closing quote markers & literal FSTRING_MIDDLE text spans
                # while STILL keeping embedded `{expr}` code tokens checked!
                excluded_spans.setdefault(fs_ln, []).append((fs_col, fs_col + len(fs_open)))
                excluded_spans.setdefault(e_ln, []).append((s_col, e_col))
                for m_s_ln, m_s_col, m_e_ln, m_e_col in mids:
                    if m_s_ln == m_e_ln:
                        excluded_spans.setdefault(m_s_ln, []).append((m_s_col, m_e_col))
                    else:
                        excluded_spans.setdefault(m_s_ln, []).append((m_s_col, len(lines[m_s_ln - 1])))
                        excluded_spans.setdefault(m_e_ln, []).append((0, m_e_col))
                        for mid_ln in range(m_s_ln + 1, m_e_ln):
                            exempt_full_lines.add(mid_ln)
            else:
                code_lines.add(fs_ln)
        elif tok.type == tokenize.COMMENT:
            excluded_spans.setdefault(s_ln, []).append((s_col, len(lines[s_ln - 1])))
        elif tok.type not in (
            tokenize.NL, tokenize.NEWLINE, tokenize.INDENT, tokenize.DEDENT,
            tokenize.ENCODING, tokenize.ENDMARKER,
        ):
            code_lines.add(s_ln)

    count = 0
    for idx, line in enumerate(lines, start=1):
        if len(line) <= limit or idx in exempt_full_lines or idx not in code_lines:
            continue
        spans = excluded_spans.get(idx)
        if not spans:
            if len(line.rstrip()) > limit:
                count += 1
            continue
        keep = [True] * len(line)
        for lo, hi in spans:
            for c in range(max(0, lo), min(len(line), hi)):
                keep[c] = False
        effective = "".join(ch for ch, k in zip(line, keep) if k).rstrip()
        if len(effective) > limit:
            count += 1
    return count


def measure_source_metrics(src: str, filename: str = "<mem>", *, tree: ast.Module | None = None) -> dict[str, int]:
    """Single-pass O(N) AST traversal for module & function/lambda complexity metrics."""
    if tree is None:
        tree = ast.parse(src, filename=filename)
    max_fn_cc = 0
    max_fn_ast = 0
    max_fn_args = 0

    def _visit(node: ast.AST, *, parent_is_class: bool = False) -> tuple[int, int]:
        nonlocal max_fn_cc, max_fn_ast, max_fn_args
        ast_n = 1
        br_n = node_branch_delta(node)
        is_cls = isinstance(node, ast.ClassDef)
        for child in ast.iter_child_nodes(node):
            c_ast, c_br = _visit(child, parent_is_class=is_cls)
            ast_n += c_ast
            br_n += c_br
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            if 1 + br_n > max_fn_cc:
                max_fn_cc = 1 + br_n
            if ast_n > max_fn_ast:
                max_fn_ast = ast_n
            is_meth = parent_is_class and not isinstance(node, ast.Lambda)
            n_args = count_fn_args(node, is_method=is_meth)
            if n_args > max_fn_args:
                max_fn_args = n_args
        return ast_n, br_n

    mod_ast, mod_branches = _visit(tree)
    return {
        "mod_ast": mod_ast,
        "mod_branches": mod_branches,
        "max_fn_cc": max_fn_cc,
        "max_fn_ast": max_fn_ast,
        "max_fn_args": max_fn_args,
        "long_code_lines": count_long_code_lines(src),
    }


def _load_ratchet() -> dict[str, Any]:
    return json.loads(RATCHET_PATH.read_text(encoding="utf-8"))


def test_zone_b_scientific_kernels_explicitly_exempt_from_zone_a_ratchet() -> None:
    ratchet = _load_ratchet()
    legacy = ratchet["zone_a_legacy_ratchet"]
    for rel in legacy:
        assert zone_of(rel) == "A", f"Non-Zone-A file {rel} must not appear in zone_a_legacy_ratchet"
    assert set(FROZEN_V4_CLEAN_MODULES).isdisjoint(legacy)
    assert dict(FROZEN_V4_CLEAN_MODULES) == dict(ratchet["frozen_v4_clean_modules"]), (
        "Keep tests/architecture_ratchet.json['frozen_v4_clean_modules'] in sync with FROZEN_V4_CLEAN_MODULES"
    )
    for rel in FROZEN_V4_CLEAN_MODULES:
        assert zone_of(rel) == "A", rel
        assert (REPO_ROOT / rel).is_file(), f"Stale frozen_v4_clean_modules entry: {rel}"
    assert ZONE_B_SCIENTIFIC_ALLOWLIST.isdisjoint(CONTROL_HELPER_MODULES)
    assert sorted(ZONE_B_SCIENTIFIC_ALLOWLIST) == sorted(ratchet["zone_b_scientific_allowlist"]), (
        "Keep tests/architecture_ratchet.json['zone_b_scientific_allowlist'] in sync with ZONE_B_SCIENTIFIC_ALLOWLIST"
    )
    for rel in ZONE_B_SCIENTIFIC_ALLOWLIST:
        assert zone_of(rel) == "B", rel
        assert (REPO_ROOT / rel).is_file(), f"Stale Zone-B allowlist entry: {rel}"
    for rel in CONTROL_HELPER_MODULES:
        assert zone_of(rel) == "A_CTRL", rel
        assert (REPO_ROOT / rel).is_file(), f"Missing control helper module: {rel}"
    # Anti-smuggling self-check: any unallowlisted new file under v3/lib/ MUST default to Zone A!
    assert zone_of("v3/lib/sneaky_control_helper.py") == "A"
    assert zone_of("v3/lib/_fit/sneaky_helper.py") == "A"
    assert zone_of("v3/lib/calib.py") == "B"
    assert zone_of("v3/lib/calib_samplers.py") == "B"
    assert zone_of("v3/_dashboard/render.py") == "C"
    assert zone_of("v3/calibration_dashboard.py") == "C"
    for req in REQUIRED_ZONE_A_MODULES:
        assert zone_of(req) == "A", req
        assert (REPO_ROOT / req).is_file(), f"Missing Zone-A module: {req}"


def test_control_helper_complexity_ratchet() -> None:
    """Enforce monotonic complexity ratchets on legacy control-plane helpers under v3/lib/."""
    ratchet = _load_ratchet()
    ctrl_ratchet: dict[str, dict[str, int]] = ratchet["control_helper_ratchet"]
    agg_budget: int = int(ratchet["control_helper_aggregate_ast"])

    regressions: list[str] = []
    tightenings: list[str] = []
    seen_ctrl: set[str] = set()
    agg_ast = 0

    for py_path in sorted(V3_ROOT.rglob("*.py")):
        rel = py_path.relative_to(REPO_ROOT).as_posix()
        if zone_of(rel) != "A_CTRL":
            continue
        seen_ctrl.add(rel)
        src, tree = load_source_and_ast(py_path)
        actual = measure_source_metrics(src, filename=rel, tree=tree)
        agg_ast += actual["mod_ast"]
        if rel not in ctrl_ratchet:
            regressions.append(f"{rel}: missing from control_helper_ratchet in tests/architecture_ratchet.json")
            continue
        budgets = ctrl_ratchet[rel]
        for metric in TRACKED_FILE_METRICS:
            act_v, bud_v = actual[metric], int(budgets[metric])
            if act_v > bud_v:
                regressions.append(f"{rel}: {metric}={act_v} > ratchet {bud_v} (+{act_v - bud_v})")
            elif needs_auto_tighten(act_v, bud_v):
                tightenings.append(
                    f"{rel}: {metric} dropped {bud_v} -> {act_v} (-{bud_v - act_v}); "
                    f"lower control_helper_ratchet in tests/architecture_ratchet.json"
                )

    for stale in sorted(set(ctrl_ratchet) - seen_ctrl):
        tightenings.append(f"{stale}: removed from CONTROL_HELPER_MODULES; delete from control_helper_ratchet")

    if agg_ast > agg_budget:
        regressions.append(f"control_helper_aggregate_ast={agg_ast} > ratchet {agg_budget} (+{agg_ast - agg_budget})")
    elif needs_auto_tighten(agg_ast, agg_budget):
        tightenings.append(
            f"control_helper_aggregate_ast dropped {agg_budget} -> {agg_ast} (-{agg_budget - agg_ast}); "
            f"lower tests/architecture_ratchet.json"
        )

    assert not regressions, "Control-helper complexity regressions:\n  - " + "\n  - ".join(regressions)
    assert not tightenings, "Control-helper ratchet auto-tighten required:\n  - " + "\n  - ".join(tightenings)


def test_zone_a_complexity_budgets_and_auto_tighten() -> None:
    ratchet = _load_ratchet()
    assert ratchet["zone_a_new_file_ceilings"] == NEW_FILE_CEILINGS
    legacy: dict[str, dict[str, int]] = ratchet["zone_a_legacy_ratchet"]
    agg_budget: int = int(ratchet["zone_a_aggregate_ast"])
    frozen_v4_budget: int = int(ratchet["frozen_v4_aggregate_ast"])
    active_v5_budget: int = int(ratchet["active_v5_aggregate_ast"])

    regressions: list[str] = []
    tightenings: list[str] = []
    seen_zone_a: set[str] = set()
    agg_ast = 0
    frozen_v4_ast = 0
    active_v5_ast = 0

    for py_path in sorted(V3_ROOT.rglob("*.py")):
        rel = py_path.relative_to(REPO_ROOT).as_posix()
        if zone_of(rel) != "A":
            continue
        seen_zone_a.add(rel)
        src, tree = load_source_and_ast(py_path)
        actual = measure_source_metrics(src, filename=rel, tree=tree)
        agg_ast += actual["mod_ast"]

        if rel in legacy:
            frozen_v4_ast += actual["mod_ast"]
            budgets = legacy[rel]
            for metric in TRACKED_FILE_METRICS:
                act_v, bud_v = actual[metric], int(budgets[metric])
                if act_v > bud_v:
                    regressions.append(f"{rel}: {metric}={act_v} > ratchet {bud_v} (+{act_v - bud_v})")
                elif needs_auto_tighten(act_v, bud_v):
                    tightenings.append(
                        f"{rel}: {metric} dropped {bud_v} -> {act_v} (-{bud_v - act_v}); "
                        f"lower tests/architecture_ratchet.json"
                    )
            if all(actual[k] <= NEW_FILE_CEILINGS[k] for k in NEW_FILE_CEILINGS):
                tightenings.append(
                    f"{rel}: now meets ALL Zone-A new-file ceilings! "
                    f"Remove from zone_a_legacy_ratchet in tests/architecture_ratchet.json"
                )
        else:
            if rel in FROZEN_V4_CLEAN_MODULES:
                frozen_v4_ast += actual["mod_ast"]
                fv4_bud = int(FROZEN_V4_CLEAN_MODULES[rel])
                if actual["mod_ast"] > fv4_bud:
                    regressions.append(f"{rel} (frozen v4 clean module): mod_ast={actual['mod_ast']} > pinned {fv4_bud}")
            else:
                active_v5_ast += actual["mod_ast"]
            for metric, ceiling in NEW_FILE_CEILINGS.items():
                if actual[metric] > ceiling:
                    regressions.append(
                        f"{rel} (new/clean Zone-A file): {metric}={actual[metric]} > strict ceiling {ceiling}"
                    )

    for stale in sorted(set(legacy) - seen_zone_a):
        tightenings.append(f"{stale}: file removed from Zone A; delete from zone_a_legacy_ratchet")

    for label, act_agg, bud_agg in (
        ("zone_a_aggregate_ast", agg_ast, agg_budget),
        ("frozen_v4_aggregate_ast", frozen_v4_ast, frozen_v4_budget),
        ("active_v5_aggregate_ast", active_v5_ast, active_v5_budget),
    ):
        if act_agg > bud_agg:
            regressions.append(f"{label}={act_agg} > ratchet {bud_agg} (+{act_agg - bud_agg})")
        elif needs_auto_tighten(act_agg, bud_agg):
            tightenings.append(
                f"{label} dropped {bud_agg} -> {act_agg} (-{bud_agg - act_agg}); "
                f"lower tests/architecture_ratchet.json"
            )

    assert not regressions, "Zone-A complexity regressions:\n  - " + "\n  - ".join(regressions)
    assert not tightenings, "Zone-A ratchet auto-tighten required:\n  - " + "\n  - ".join(tightenings)


def test_architecture_ratchet_monotonic_against_git_head() -> None:
    curr = _load_ratchet()
    git_prev = load_git_ref_ratchet()
    if git_prev is None:
        pytest.skip("No prior architecture_ratchet.json on base branch yet")
    ref_name, prev = git_prev
    viols = check_ratchet_monotonicity(prev, curr)
    assert not viols, f"Ratchet loosened relative to {ref_name}:\n  - " + "\n  - ".join(viols)


def test_ratchet_monotonicity_self_checks() -> None:
    curr = _load_ratchet()
    # 1. Aggregate AST inflation rejected unless explicitly approved (total, frozen v4, active v5)
    for agg_k in ("zone_a_aggregate_ast", "frozen_v4_aggregate_ast", "active_v5_aggregate_ast"):
        inflated = copy.deepcopy(curr)
        inflated["ratchet_increase_approved"] = []
        inflated[agg_k] = int(curr[agg_k]) + 100
        assert check_ratchet_monotonicity(curr, inflated), f"Expected monotonicity failure on inflated {agg_k}"
        inflated["ratchet_increase_approved"] = [agg_k]
        assert check_ratchet_monotonicity(curr, inflated) == []

    # 2. Smuggled cyclic edge inside existing SCC rejected
    bad_cyc = copy.deepcopy(curr)
    bad_cyc["dag_baseline_cyclic_edges"].append(["v3.brief_format", "v3.snapshots"])
    assert check_ratchet_monotonicity(curr, bad_cyc), "Expected failure on new cyclic edge"

    # 3. Loosened new_prompt_ceilings & newly grandfathered prompt entries rejected
    bad_pnc = copy.deepcopy(curr)
    bad_pnc["prompt_budgets"]["new_prompt_ceilings"]["bytes"] = 9999
    assert check_ratchet_monotonicity(curr, bad_pnc), "Expected failure on loosened new_prompt_ceilings"

    bad_new_p = copy.deepcopy(curr)
    bad_new_p["prompt_budgets"]["prompts"]["NEW_GRANDFATHERED_PROMPT"] = {"bytes": 5000, "max_line_bytes": 500, "max_paragraph_bytes": 2000}
    assert check_ratchet_monotonicity(curr, bad_new_p), "Expected failure on newly grandfathered prompt"

    # 4. Control-helper ratchet inflation & newly smuggled helper entries rejected unless approved
    bad_ch_agg = copy.deepcopy(curr)
    bad_ch_agg["ratchet_increase_approved"] = []
    bad_ch_agg["control_helper_aggregate_ast"] = int(curr["control_helper_aggregate_ast"]) + 50
    assert check_ratchet_monotonicity(curr, bad_ch_agg), "Expected failure on inflated control_helper_aggregate_ast"

    bad_ch_file = copy.deepcopy(curr)
    bad_ch_file["ratchet_increase_approved"] = []
    bad_ch_file["control_helper_ratchet"]["v3/lib/v5_audit_helpers.py"]["mod_ast"] += 1
    assert check_ratchet_monotonicity(curr, bad_ch_file), "Expected failure on inflated control_helper_ratchet file"

    bad_ch_new = copy.deepcopy(curr)
    bad_ch_new["ratchet_increase_approved"] = []
    bad_ch_new["control_helper_ratchet"]["v3/lib/smuggled_ctrl.py"] = dict(NEW_FILE_CEILINGS)
    assert check_ratchet_monotonicity(curr, bad_ch_new), "Expected failure on newly added control_helper_ratchet entry"

    bad_zb = copy.deepcopy(curr)
    bad_zb["ratchet_increase_approved"] = []
    bad_zb["zone_b_scientific_allowlist"].append("v3/lib/smuggled_sci.py")
    assert check_ratchet_monotonicity(curr, bad_zb), "Expected failure on unapproved zone_b_scientific_allowlist expansion"

    bad_fv4 = copy.deepcopy(curr)
    bad_fv4["ratchet_increase_approved"] = []
    bad_fv4["frozen_v4_clean_modules"]["v3/v5_workflow.py"] = 5832
    assert check_ratchet_monotonicity(curr, bad_fv4), "Expected failure on unapproved frozen_v4_clean_modules expansion"

    bad_fv4_grow = copy.deepcopy(curr)
    bad_fv4_grow["ratchet_increase_approved"] = []
    bad_fv4_grow["frozen_v4_clean_modules"]["v3/handoff.py"] += 1
    assert check_ratchet_monotonicity(curr, bad_fv4_grow), "Expected failure on unapproved frozen_v4_clean_modules AST growth"

    # First-introduction anti-smuggling: absent key in predecessor rejects unapproved additions AND inflated ceilings
    prev_no_fv4 = copy.deepcopy(curr)
    prev_no_fv4.pop("frozen_v4_clean_modules", None)
    assert check_ratchet_monotonicity(prev_no_fv4, bad_fv4), "Expected failure when predecessor lacks frozen_v4_clean_modules"
    bad_fv4_init_inflate = copy.deepcopy(curr)
    bad_fv4_init_inflate["frozen_v4_clean_modules"]["v3/handoff.py"] = 6500
    assert check_ratchet_monotonicity(prev_no_fv4, bad_fv4_init_inflate), (
        "Expected failure when initial frozen_v4_clean_modules ceiling exceeds approved 0->1256 bound"
    )

    # Bounded old->new aggregate transition approvals cannot be reused for larger bumps
    bad_reuse = copy.deepcopy(curr)
    bad_reuse["ratchet_increase_approved"] = ["zone_a_aggregate_ast:342364->343620"]
    bad_reuse["zone_a_aggregate_ast"] = int(curr["zone_a_aggregate_ast"]) + 100
    assert check_ratchet_monotonicity(curr, bad_reuse), "Expected failure when reusing bounded aggregate approval"


def test_complexity_gate_self_checks_anti_gaming() -> None:
    # Multiline string body >140 chars is excluded, while >140 chars of executable code on opening/closing line IS caught!
    src_multiline = 'PROMPT = """\n' + ("x" * 200) + '\n"""\n# ' + ("y" * 200) + "\n"
    assert count_long_code_lines(src_multiline) == 0
    src_open_sneak = "val = " + ("1 + " * 40) + 'len("""\nhidden\n""")\n'
    assert count_long_code_lines(src_open_sneak) == 1
    src_close_sneak = 's = """\nbody\n""" + ' + ("'a' + " * 30) + "'b'\n"
    assert count_long_code_lines(src_close_sneak) == 1

    # P1.6: Lambdas and comprehension generator loops MUST count toward max_fn_args & max_fn_cc
    lam_src = "f = lambda a, b, c, d, e, f, g, h: " + " and ".join(["a"] * 26) + "\n"
    m_lam = measure_source_metrics(lam_src)
    assert m_lam["max_fn_args"] == 8 > NEW_FILE_CEILINGS["max_fn_args"]
    assert m_lam["max_fn_cc"] >= 26 > NEW_FILE_CEILINGS["max_fn_cc"]

    comp_src = "def f(xs):\n    return [" + "0 " + " ".join(f"for x{i} in xs" for i in range(25)) + "]\n"
    m_comp = measure_source_metrics(comp_src)
    assert m_comp["max_fn_cc"] >= 26 > NEW_FILE_CEILINGS["max_fn_cc"]

    # Nested closure complexity counts toward enclosing function
    nested_src = (
        "def outer(a, b, c, d, e, f, g, h):\n"
        "    def inner(x):\n"
        "        return 1 if (x and a and b and c) else 2\n"
        "    return inner(a)\n"
    )
    m_nest = measure_source_metrics(nested_src)
    assert m_nest["max_fn_args"] == 8
    assert m_nest["max_fn_cc"] >= 5

    # Auto-tighten threshold check (>=5% AND >=10 units)
    assert needs_auto_tighten(90, 100) is True
    assert needs_auto_tighten(91, 100) is False
    assert needs_auto_tighten(950, 1000) is True
    assert needs_auto_tighten(951, 1000) is False
