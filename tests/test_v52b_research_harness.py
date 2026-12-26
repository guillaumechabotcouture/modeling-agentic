"""Tests for Zone-B Open-Science builder harness (`v3/lib/research_builder.py`) and `v5_cli` wiring."""
from __future__ import annotations

import argparse
import json
import threading
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from v3.adapters._proc import accepts_kwarg
from v3.lib.research_builder import (
    HARNESS_MODES,
    ReadOnlyMutationError,
    advisory_log_root,
    branch_lens_guidance,
    build_harness_addendum,
    generate_data_dossier,
    safe_log_slug,
    wrap_builder_fn,
    write_quickstart_card,
)
from v3.v5_cli import add_v5_cli_args, make_cli_agents


def _seed_workspace(root: Path) -> Path:
    dc = root / "data_collected"
    (dc / "sub").mkdir(parents=True, exist_ok=True)
    pd.DataFrame({
        "year": [2018, 2019, 2020, 2021],
        "region": ["North", "North", "South", "South"],
        "cases": [10.0, 0.0, 45.0, float("nan")],
    }).to_csv(dc / "surveillance.csv", index=False)
    (dc / "meta.json").write_text(json.dumps({"sources": ["a", "b"], "currency": "USD"}), encoding="utf-8")
    (dc / "sub" / "cost_report.pdf").write_bytes(b"%PDF-1.4\nfake-bytes\n")
    (dc / "bad.csv").write_bytes(b"\x00\x01\xff")
    (dc / ".hidden.csv").write_text("x\n1\n", encoding="utf-8")
    return root


def test_generate_data_dossier_profiles_and_enforces_symlink_isolation(tmp_path: Path) -> None:
    ws = _seed_workspace(tmp_path / "ws")
    outside = tmp_path / "vault_secret.csv"
    outside.write_text("period,cases\n2099,9999\n", encoding="utf-8")
    (ws / "data_collected" / "escape_link.csv").symlink_to(outside)

    out_p = ws / "scratch" / "data_dossier.md"
    dossier = generate_data_dossier(ws, out_path=out_p)
    assert out_p.is_file()
    assert "data_collected/surveillance.csv" in dossier
    assert "year=[2018 .. 2021]" in dossier
    assert "region(2): [North, South]" in dossier
    assert "miss=25%" in dossier
    assert "zero=33%" in dossier
    assert "data_collected/meta.json" in dossier
    assert "sources, currency" in dossier
    assert "data_collected/sub/cost_report.pdf" in dossier
    # Hidden files and symlinks escaping work_dir must NEVER be read or indexed
    assert "escape_link" not in dossier
    assert "9999" not in dossier
    assert ".hidden.csv" not in dossier

    # Symlinked output target must be rejected
    bad_link = ws / "scratch" / "evil_dossier.md"
    bad_link.symlink_to(outside)
    with pytest.raises(ValueError, match="symlink"):
        generate_data_dossier(ws, out_path=bad_link)


def test_research_builder_zero_domain_literals_and_branch_lenses() -> None:
    assert HARNESS_MODES == ("plain", "research_loop", "sprint")
    src = Path(__file__).resolve().parents[1] / "v3" / "lib" / "research_builder.py"
    low = src.read_text(encoding="utf-8").lower()
    for term in ("polio", "measles", "covid", "cholera", "tuberculosis", "influenza", "malaria", "dengue"):
        assert term not in low, f"Domain literal {term!r} found in research_builder.py"

    l_single = branch_lens_guidance("branch_0", 1)
    l_b0 = branch_lens_guidance("branch_0", 2)
    l_b1 = branch_lens_guidance("branch_1", 2)
    l_b2 = branch_lens_guidance("branch_2", 3)
    assert "competing-hypothesis" in l_single.lower()
    assert "state-space" in l_b0.lower()
    assert "endogenous" in l_b1.lower()
    assert "stacking" in l_b2.lower()
    assert len({l_b0, l_b1, l_b2}) == 3

    for bad_mode in ("bogus_mode", "quickstart", "research_loop_check"):
        with pytest.raises(ValueError, match="Unknown"):
            build_harness_addendum(bad_mode, tag="branch_0")


def test_wrap_builder_plain_and_research_loop(tmp_path: Path) -> None:
    ws0 = _seed_workspace(tmp_path / "b0")
    ws1 = _seed_workspace(tmp_path / "b1")
    calls: list[tuple[str, str, Path]] = []

    def base_builder(prompt: str, work_dir: Path, tag: str, *, cancel_event: threading.Event | None = None) -> dict[str, Any]:
        calls.append((tag, prompt, Path(work_dir)))
        return {"rc": 0, "reap_quiesced": True, "cost_usd": 1.25}

    assert wrap_builder_fn(base_builder, harness="plain") is base_builder

    # Research loop: writes dossier + quickstart and assigns distinct lenses to branch_0 vs branch_1
    w_rl = wrap_builder_fn(base_builder, harness="research_loop", parallel_branches=2)
    assert accepts_kwarg(w_rl, "cancel_event")
    res0 = w_rl("BASE_PROMPT", ws0, "branch_0", cancel_event=threading.Event())
    w_rl("BASE_PROMPT", ws1, "branch_1")
    assert res0["rc"] == 0
    assert (ws0 / "scratch" / "v5_quickstart.md").is_file()
    assert (ws0 / "scratch" / "data_dossier.md").is_file()
    assert (ws1 / "scratch" / "data_dossier.md").is_file()
    p0, p1 = calls[-2][1], calls[-1][1]
    assert "Branch 0 lens" in p0 and "Branch 1 lens" in p1
    assert "rolling_bakeoff" in p0 and "self_audit_model" in p0

    # Repair tag gets concise repair contract rather than full 4-step build loop
    w_rl("REPAIR_PROMPT", ws0, "branch_0:repair_1")
    assert "Zone-B Repair & Self-Audit Contract" in calls[-1][1]
    assert "Branch 0 lens" not in calls[-1][1]

    # Pre-cancelled event aborts immediately without invoking base_builder
    ev = threading.Event()
    ev.set()
    n_before = len(calls)
    r_can = w_rl("BASE_PROMPT", ws0, "branch_0", cancel_event=ev)
    assert r_can["cancelled"] is True and r_can["rc"] == 143 and r_can["reap_quiesced"] is True
    assert len(calls) == n_before


def test_v5_cli_wires_builder_harness_and_sprint_flags(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ap = argparse.ArgumentParser()
    add_v5_cli_args(ap)
    parsed = ap.parse_args([
        "--pipeline", "v5",
        "--v5-builder-harness", "sprint",
        "--v5-max-sprints", "3",
        "--v5-sprint-budget-usd", "8.5",
        "--v5-sprint-evaluator", "llm",
        "--v5-parallel-branches", "2",
    ])
    assert parsed.v5_builder_harness == "sprint"
    assert parsed.v5_builder_harness in HARNESS_MODES
    assert parsed.v5_max_sprints == 3
    assert parsed.v5_sprint_budget_usd == pytest.approx(8.5)
    assert parsed.v5_sprint_evaluator == "llm"

    calls: list[dict[str, Any]] = []

    def fake_provider(provider: str, prompt: str, *, model: str, cwd: Path, cfg_dir: Path, log_path: Path, opts: Any) -> dict[str, Any]:
        calls.append({"provider": provider, "model": model, "read_only": opts.get("read_only"), "log": log_path.name, "prompt": prompt})
        return {"rc": 0, "timed_out": False, "final_text": "ok"}

    import v3.v5_cli as v5_cli_mod

    monkeypatch.setattr(v5_cli_mod, "_run_provider_cli", fake_provider)
    args = argparse.Namespace(
        builder="claude", builder_model="claude-opus-5-5",
        critic="openai_api", critic_model="gpt-6.2-sol-healthcare", critic_fallback_model=None,
        idle_timeout=60, max_budget_usd=None,
        v5_parallel_branches=2, v5_builder_harness="research_loop",
    )
    builder_fn, _, _, _ = make_cli_agents(args, "STUDY_BRIEF", tmp_path / "logs", tmp_path / "state")
    assert accepts_kwarg(builder_fn, "cancel_event")

    ws = _seed_workspace(tmp_path / "app")
    res = builder_fn("STAGE2A_PROMPT", ws, "branch_1", cancel_event=threading.Event())
    assert res["rc"] == 0 and res["reap_quiesced"] is True
    assert len(calls) == 1
    assert calls[0]["provider"] == "claude" and calls[0]["read_only"] is False
    assert "Branch 1 lens" in calls[0]["prompt"]
    assert (ws / "scratch" / "v5_quickstart.md").is_file()
    assert (ws / "scratch" / "data_dossier.md").is_file()
    qc = write_quickstart_card(ws)
    assert qc.is_file()


def test_v52b_codex_adversarial_regressions(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Regressions for Codex adversarial review invariants (seal isolation, slugs, strict JSON, RO guard)."""
    from v3.schema import SchemaError
    import v3.v5_cli as v5_cli_mod

    ws = _seed_workspace(tmp_path / "p1_ws")

    # P1-3: Sealed data_collected/ must NOT mix stale unapproved legacy data/ files, and separates drivers/
    ws_seal = _seed_workspace(tmp_path / "p1_seal")
    (ws_seal / "data").mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"year": [2023, 2024], "cases": [999.0, 888.0]}).to_csv(
        ws_seal / "data" / "previous_observations.csv", index=False
    )
    (ws_seal / "data_collected" / "drivers").mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"year": [2018, 2024], "rainfall": [1.2, 2.3]}).to_csv(
        ws_seal / "data_collected" / "drivers" / "climate.csv", index=False
    )
    dos = generate_data_dossier(ws_seal)
    assert "previous_observations.csv" not in dos
    assert "999" not in dos
    assert "Exogenous Driver / Covariate Tables" in dos
    assert "data_collected/drivers/climate.csv" in dos

    # P2-1: Callback without cancel_event invoked ONCE even if it raises TypeError internally
    invocations = 0

    def bad_inner(prompt: str, work_dir: Path, tag: str) -> dict[str, Any]:
        nonlocal invocations
        invocations += 1
        raise TypeError("internal error mentioning cancel_event")

    w_once = wrap_builder_fn(bad_inner, harness="research_loop")
    with pytest.raises(TypeError, match="internal error"):
        w_once("P", ws, "branch_0", cancel_event=threading.Event())
    assert invocations == 1

    # P2-3: Relative work_dir does NOT create app/app/scratch/
    rel_ws = tmp_path / "rel_parent" / "app"
    _seed_workspace(rel_ws)
    monkeypatch.chdir(tmp_path / "rel_parent")
    w_rel = wrap_builder_fn(
        lambda p, wd, t, *, cancel_event=None: {"rc": 0, "reap_quiesced": True},
        harness="research_loop",
    )
    w_rel("P", Path("app"), "branch_0")
    assert (rel_ws / "scratch" / "data_dossier.md").is_file()
    assert not (rel_ws / "app").exists()

    # P2-5: ReadOnlyMutationError propagates cleanly from v5_cli critic runner
    def mutating_prov(*_a: Any, **_kw: Any) -> dict[str, Any]:
        return {"rc": 0, "timed_out": False, "final_text": "[]", "read_only_mutations": ["model/x.py"]}

    monkeypatch.setattr(v5_cli_mod, "_run_provider_cli", mutating_prov)
    ns = argparse.Namespace(
        builder="claude", builder_model="claude-opus-5-5",
        critic="codex", critic_model="gpt-6.3-astra", critic_fallback_model=None,
        idle_timeout=60, max_budget_usd=None,
        v5_parallel_branches=1, v5_builder_harness="plain",
    )
    _, critic_fn, _, _ = make_cli_agents(ns, "BRIEF", tmp_path / "logs_mut", tmp_path / "state_mut")
    with pytest.raises(ReadOnlyMutationError, match="mutated"):
        critic_fn("CRITIC_PROMPT", ws, "sha256:0123456789abcdef")

    # P2-6 & P2-7 & P3-2: Advisory log stays outside work_dir when log_dir==app/v3_logs; slugs bounded & collision-free
    assert advisory_log_root(ws / "v3_logs", tmp_path / "st", ws) == (tmp_path / "st" / "advisory_logs")
    assert advisory_log_root(tmp_path / "ext_logs", tmp_path / "st", ws) == (tmp_path / "ext_logs")
    long_a, long_b = "branch_" + ("a" * 120) + "_1", "branch_" + ("a" * 120) + "_2"
    slug_a, slug_b = safe_log_slug(long_a), safe_log_slug(long_b)
    assert len(slug_a) <= 45 and slug_a != slug_b
    d1 = "sha256:0123456789abcdef00001111"
    d2 = "sha256:0123456789abcde000002222"
    assert safe_log_slug(d1) != safe_log_slug(d2) and len(safe_log_slug(d1)) == len("sha256_") + 16

    # P3-1: Strict JSON rejects NaN, Infinity, overflowing float 1e999, and oversized int
    for bad_json in ("[NaN]", "[Infinity]", "[-Infinity]", "[1e999]", "[" + ("9" * 5000) + "]"):
        with pytest.raises(SchemaError):
            v5_cli_mod.extract_critic_findings_json(bad_json)
