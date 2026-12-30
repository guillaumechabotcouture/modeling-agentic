"""Shared stdlib-only AST loader, complexity primitives, and ratchet monotonicity helpers for CI gates."""
from __future__ import annotations

import ast
import functools
import json
import os
import subprocess
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
V3_ROOT = REPO_ROOT / "v3"
RATCHET_PATH = Path(__file__).resolve().parent / "architecture_ratchet.json"


@functools.lru_cache(maxsize=256)
def _parse_cached(path_str: str, mtime_ns: int, size: int) -> tuple[str, ast.Module]:
    p = Path(path_str)
    src = p.read_text(encoding="utf-8")
    return src, ast.parse(src, filename=path_str)


def load_source_and_ast(path: Path) -> tuple[str, ast.Module]:
    st = path.stat()
    return _parse_cached(str(path), st.st_mtime_ns, st.st_size)


def node_branch_delta(node: ast.AST) -> int:
    """Count decision/branch increment for one AST node (incl. comprehension generator loops & filters)."""
    if isinstance(node, (ast.If, ast.IfExp, ast.For, ast.AsyncFor, ast.While, ast.ExceptHandler)):
        return 1
    if hasattr(ast, "match_case") and isinstance(node, ast.match_case):
        return 1
    if isinstance(node, ast.comprehension):
        return 1 + len(node.ifs)
    if isinstance(node, ast.BoolOp):
        return max(0, len(node.values) - 1)
    return 0


def needs_auto_tighten(actual: int, budget: int) -> bool:
    drop = budget - actual
    return budget > 0 and drop >= 10 and (drop / budget) >= 0.05


def _git_output(args: list[str]) -> str | None:
    try:
        proc = subprocess.run(
            ["git", *args],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0:
        return None
    return proc.stdout.strip()


def _read_ratchet_at_ref(ref: str) -> dict[str, Any] | None:
    raw = _git_output(["show", f"{ref}:tests/architecture_ratchet.json"])
    if not raw:
        return None
    try:
        data = json.loads(raw)
        return data if isinstance(data, dict) else None
    except json.JSONDecodeError:
        return None


def resolve_git_baseline_refs() -> list[tuple[str, str]]:
    """Return ordered `(label, git_ref)` candidates for monotonicity comparison (never comparing a clean HEAD to itself)."""
    candidates: list[tuple[str, str]] = []
    seen_refs: set[str] = set()

    def _add(label: str, ref: str | None) -> None:
        if ref and ref not in seen_refs:
            seen_refs.add(ref)
            candidates.append((label, ref))

    # 1. GitHub Actions PR base branch (`GITHUB_BASE_REF`) -> merge-base with origin/<base>
    gh_base = os.environ.get("GITHUB_BASE_REF", "").strip()
    if gh_base:
        base_remote = f"origin/{gh_base}"
        mb = _git_output(["merge-base", "HEAD", base_remote])
        _add(f"merge-base(HEAD, {base_remote})", mb or base_remote)

    # 2. Feature branch ahead of `origin/main` -> merge-base with `origin/main`
    head_sha = _git_output(["rev-parse", "HEAD"])
    main_sha = _git_output(["rev-parse", "origin/main"])
    if main_sha and head_sha != main_sha:
        mb_main = _git_output(["merge-base", "HEAD", "origin/main"])
        _add("merge-base(HEAD, origin/main)", mb_main or "origin/main")

    # 3. `HEAD` ONLY when working tree has uncommitted edits to `tests/architecture_ratchet.json`
    wt_dirty = _git_output(["status", "--porcelain", "--", "tests/architecture_ratchet.json"])
    if wt_dirty and head_sha:
        _add("HEAD (uncommitted ratchet edit)", "HEAD")
    elif head_sha and head_sha == main_sha:
        # Clean commit directly on main (e.g., push event to main): compare against parent commit `HEAD~1`
        parent_sha = _git_output(["rev-parse", "HEAD~1"])
        _add("HEAD~1", parent_sha)

    return candidates


def load_git_ref_ratchet() -> tuple[str, dict[str, Any]] | None:
    """Return `(label, parsed_ratchet)` from the highest-priority git baseline ref, or None if none exists yet."""
    for label, ref in resolve_git_baseline_refs():
        data = _read_ratchet_at_ref(ref)
        if data is not None:
            return label, data
    return None


def check_ratchet_monotonicity(prev: dict[str, Any], curr: dict[str, Any]) -> list[str]:
    """Ensure `tests/architecture_ratchet.json` never loosens ceilings vs a committed baseline without explicit approval."""
    approved = set(str(x) for x in (curr.get("ratchet_increase_approved") or ()))
    violations: list[str] = []

    def _check_non_inc(key: str, old_v: int, new_v: int) -> None:
        if new_v > old_v and key not in approved and f"{key}:{old_v}->{new_v}" not in approved:
            violations.append(f"{key} increased {old_v} -> {new_v} without '{key}' in ratchet_increase_approved")

    for agg_k in ("zone_a_aggregate_ast", "frozen_v4_aggregate_ast", "active_v5_aggregate_ast"):
        if agg_k in prev and agg_k in curr:
            _check_non_inc(agg_k, int(prev[agg_k]), int(curr[agg_k]))

    prev_nc = prev.get("zone_a_new_file_ceilings") or {}
    curr_nc = curr.get("zone_a_new_file_ceilings") or {}
    for m_name, new_v in sorted(curr_nc.items()):
        if m_name in prev_nc:
            _check_non_inc(f"zone_a_new_file_ceilings:{m_name}", int(prev_nc[m_name]), int(new_v))

    prev_leg = prev.get("zone_a_legacy_ratchet") or {}
    curr_leg = curr.get("zone_a_legacy_ratchet") or {}
    for rel, metrics in sorted(curr_leg.items()):
        if rel not in prev_leg:
            key = f"zone_a_legacy_ratchet:{rel}"
            if key not in approved:
                violations.append(f"newly grandfathered legacy file '{rel}' added without '{key}' in ratchet_increase_approved")
            continue
        for m_name, new_v in sorted(metrics.items()):
            if m_name in prev_leg[rel]:
                _check_non_inc(f"zone_a_legacy_ratchet:{rel}:{m_name}", int(prev_leg[rel][m_name]), int(new_v))

    if "control_helper_aggregate_ast" in prev and "control_helper_aggregate_ast" in curr:
        _check_non_inc(
            "control_helper_aggregate_ast",
            int(prev["control_helper_aggregate_ast"]),
            int(curr["control_helper_aggregate_ast"]),
        )

    if "control_helper_ratchet" in prev:
        prev_ctrl = prev.get("control_helper_ratchet") or {}
        curr_ctrl = curr.get("control_helper_ratchet") or {}
        for rel, metrics in sorted(curr_ctrl.items()):
            if rel not in prev_ctrl:
                key = f"control_helper_ratchet:{rel}"
                if key not in approved:
                    violations.append(
                        f"newly added control helper '{rel}' in control_helper_ratchet "
                        f"without '{key}' in ratchet_increase_approved"
                    )
                continue
            for m_name, new_v in sorted(metrics.items()):
                if m_name in prev_ctrl[rel]:
                    _check_non_inc(f"control_helper_ratchet:{rel}:{m_name}", int(prev_ctrl[rel][m_name]), int(new_v))

    if "zone_b_scientific_allowlist" in prev:
        prev_zb = set(prev.get("zone_b_scientific_allowlist") or ())
        curr_zb = set(curr.get("zone_b_scientific_allowlist") or ())
        for rel in sorted(curr_zb - prev_zb):
            key = f"zone_b_scientific_allowlist:{rel}"
            if key not in approved:
                violations.append(
                    f"new Zone-B allowlist entry '{rel}' added without '{key}' in ratchet_increase_approved"
                )

    raw_prev_fv4 = prev.get("frozen_v4_clean_modules") or {}
    raw_curr_fv4 = curr.get("frozen_v4_clean_modules") or {}
    prev_fv4 = dict(raw_prev_fv4) if isinstance(raw_prev_fv4, dict) else {str(r): 0 for r in raw_prev_fv4}
    curr_fv4 = dict(raw_curr_fv4) if isinstance(raw_curr_fv4, dict) else {str(r): 0 for r in raw_curr_fv4}
    for rel, new_ast in sorted(curr_fv4.items()):
        old_ast = int(prev_fv4.get(rel, 0))
        _check_non_inc(f"frozen_v4_clean_modules:{rel}", old_ast, int(new_ast))

    prev_pb = prev.get("prompt_budgets") or {}
    curr_pb = curr.get("prompt_budgets") or {}
    if "total_bytes" in prev_pb and "total_bytes" in curr_pb:
        _check_non_inc("prompt_budgets.total_bytes", int(prev_pb["total_bytes"]), int(curr_pb["total_bytes"]))

    prev_pnc = prev_pb.get("new_prompt_ceilings") or {}
    curr_pnc = curr_pb.get("new_prompt_ceilings") or {}
    for m_name, new_v in sorted(curr_pnc.items()):
        if m_name in prev_pnc:
            _check_non_inc(f"prompt_budgets.new_prompt_ceilings:{m_name}", int(prev_pnc[m_name]), int(new_v))

    prev_prompts = prev_pb.get("prompts") or {}
    curr_prompts = curr_pb.get("prompts") or {}
    for p_name, metrics in sorted(curr_prompts.items()):
        if p_name not in prev_prompts:
            key = f"prompt_budgets:prompts:{p_name}"
            if key not in approved:
                violations.append(f"newly grandfathered prompt entry '{p_name}' added without '{key}' in ratchet_increase_approved")
            continue
        for m_name, new_v in sorted(metrics.items()):
            if m_name in prev_prompts[p_name]:
                _check_non_inc(f"prompt_budgets:{p_name}:{m_name}", int(prev_prompts[p_name][m_name]), int(new_v))

    prev_debt = {tuple(e) for e in (prev.get("dag_debt_edges") or ())}
    curr_debt = {tuple(e) for e in (curr.get("dag_debt_edges") or ())}
    for edge in sorted(curr_debt - prev_debt):
        key = f"dag_debt_edges:{edge[0]}->{edge[1]}"
        if key not in approved:
            violations.append(f"new DAG debt edge {edge[0]} -> {edge[1]} added without '{key}' in ratchet_increase_approved")

    prev_cyc = {tuple(e) for e in (prev.get("dag_baseline_cyclic_edges") or ())}
    curr_cyc = {tuple(e) for e in (curr.get("dag_baseline_cyclic_edges") or ())}
    for edge in sorted(curr_cyc - prev_cyc):
        key = f"dag_baseline_cyclic_edges:{edge[0]}->{edge[1]}"
        if key not in approved:
            violations.append(
                f"new cyclic edge {edge[0]} -> {edge[1]} added to dag_baseline_cyclic_edges "
                f"without '{key}' in ratchet_increase_approved"
            )

    prev_sccs = {tuple(sorted(c)) for c in (prev.get("dag_baseline_sccs") or ())}
    curr_sccs = {tuple(sorted(c)) for c in (curr.get("dag_baseline_sccs") or ())}
    for comp in sorted(curr_sccs):
        if not any(set(comp).issubset(set(p)) for p in prev_sccs):
            key = f"dag_baseline_sccs:{','.join(comp)}"
            if key not in approved:
                violations.append(f"new/enlarged baseline SCC {list(comp)} added without '{key}' in ratchet_increase_approved")

    prev_sniff = set(prev.get("workspace_version_sniffers") or ())
    curr_sniff = set(curr.get("workspace_version_sniffers") or ())
    for sn in sorted(curr_sniff - prev_sniff):
        key = f"workspace_version_sniffers:{sn}"
        if key not in approved:
            violations.append(f"new workspace version sniffer '{sn}' added without '{key}' in ratchet_increase_approved")

    prev_exp = prev.get("experimental_flag_expiry") or {}
    curr_exp = curr.get("experimental_flag_expiry") or {}
    for flg, new_mm in sorted(curr_exp.items()):
        if flg in prev_exp and tuple(new_mm) > tuple(prev_exp[flg]):
            key = f"experimental_flag_expiry:{flg}"
            if key not in approved:
                violations.append(
                    f"experimental flag '{flg}' expiry extended {prev_exp[flg]} -> {new_mm} "
                    f"without '{key}' in ratchet_increase_approved"
                )
    return violations
