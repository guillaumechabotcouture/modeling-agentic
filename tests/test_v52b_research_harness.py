"""Tests for v5.2b Zone-B Open-Science builder harness (`v3/lib/research_builder.py`) and `v5_cli` wiring."""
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
    PRE_MCMC_ADVISORY_PROMPT,
    branch_lens_guidance,
    build_harness_addendum,
    generate_data_dossier,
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

    with pytest.raises(ValueError, match="Unknown"):
        build_harness_addendum("bogus_mode", tag="branch_0")


def test_wrap_builder_plain_quickstart_and_research_loop(tmp_path: Path) -> None:
    ws0 = _seed_workspace(tmp_path / "b0")
    ws1 = _seed_workspace(tmp_path / "b1")
    calls: list[tuple[str, str, Path]] = []

    def base_builder(prompt: str, work_dir: Path, tag: str, *, cancel_event: threading.Event | None = None) -> dict[str, Any]:
        calls.append((tag, prompt, Path(work_dir)))
        return {"rc": 0, "reap_quiesced": True, "cost_usd": 1.25}

    assert wrap_builder_fn(base_builder, harness="plain") is base_builder

    # Quickstart mode: writes quickstart card only, preserves cancel_event signature
    w_qs = wrap_builder_fn(base_builder, harness="quickstart", parallel_branches=2)
    assert accepts_kwarg(w_qs, "cancel_event")
    res_qs = w_qs("BASE_PROMPT", ws0, "branch_0", cancel_event=threading.Event())
    assert res_qs["rc"] == 0
    assert (ws0 / "scratch" / "v5_quickstart.md").is_file()
    assert not (ws0 / "scratch" / "data_dossier.md").exists()
    assert "scratch/v5_quickstart.md" in calls[-1][1]

    # Research loop: writes dossier + quickstart and assigns distinct lenses to branch_0 vs branch_1
    w_rl = wrap_builder_fn(base_builder, harness="research_loop", parallel_branches=2)
    w_rl("BASE_PROMPT", ws0, "branch_0")
    w_rl("BASE_PROMPT", ws1, "branch_1")
    assert (ws0 / "scratch" / "data_dossier.md").is_file()
    assert (ws1 / "scratch" / "data_dossier.md").is_file()
    p0, p1 = calls[-2][1], calls[-1][1]
    assert "Branch 0 lens" in p0 and "Branch 1 lens" in p1
    assert "rolling_bakeoff" in p0 and "self_audit_model" in p0

    # Repair tag gets concise repair contract rather than full 4-step build loop
    w_rl("REPAIR_PROMPT", ws0, "branch_0:repair_1")
    assert "Zone-B Repair & Self-Audit Contract" in calls[-1][1]
    assert "Branch 0 lens" not in calls[-1][1]


def test_wrap_builder_research_loop_check_two_phase_advisory_and_cancel(tmp_path: Path) -> None:
    ws = _seed_workspace(tmp_path / "check_ws")
    seen_builder: list[tuple[str, str]] = []
    seen_adv: list[tuple[str, str]] = []

    def base_builder(prompt: str, work_dir: Path, tag: str, *, cancel_event: threading.Event | None = None) -> dict[str, Any]:
        seen_builder.append((tag, prompt))
        if tag.endswith("__design"):
            return {"rc": 0, "reap_quiesced": True, "cost_usd": 1.1, "seconds": 12.0, "turns": 8}
        return {"rc": 0, "reap_quiesced": True, "cost_usd": 2.4, "seconds": 30.0, "turns": 15}

    def adv_fn(prompt: str, work_dir: Path, tag: str, *, cancel_event: threading.Event | None = None) -> str:
        seen_adv.append((tag, prompt))
        return "- Check lever_scale=0.5 monotonicity.\n- Include secondary surveillance denominator."

    wrapped = wrap_builder_fn(base_builder, harness="research_loop_check", parallel_branches=2, advisory_fn=adv_fn)
    res = wrapped("BASE_PROMPT", ws, "branch_0", cancel_event=threading.Event())
    assert [t for t, _ in seen_builder] == ["branch_0__design", "branch_0"]
    assert [t for t, _ in seen_adv] == ["branch_0__advisory"]
    assert seen_adv[0][1] == PRE_MCMC_ADVISORY_PROMPT
    assert "Phase 1" in seen_builder[0][1] and "Phase 2" in seen_builder[1][1]
    assert "scratch/pre_mcmc_advisory.md" in seen_builder[1][1]
    adv_text = (ws / "scratch" / "pre_mcmc_advisory.md").read_text(encoding="utf-8")
    assert "lever_scale=0.5" in adv_text
    assert res["cost_usd"] == pytest.approx(3.5)
    assert res["seconds"] == pytest.approx(42.0)
    assert res["turns"] == 23
    assert res["reap_quiesced"] is True
    assert res["harness_phases"]["advisory"]["status"] == "ok"

    # Repair tags must NOT split into Phase 1/2 or invoke advisory
    seen_builder.clear()
    seen_adv.clear()
    wrapped("CRITIC_REPAIR", ws, "critic_repair_1")
    assert [t for t, _ in seen_builder] == ["critic_repair_1"]
    assert seen_adv == []

    # Advisory failure must fail-open cleanly without killing Phase 2
    def bad_adv(*_a: Any, **_kw: Any) -> str:
        raise RuntimeError("transient 502")

    seen_builder.clear()
    ws2 = _seed_workspace(tmp_path / "fail_open_ws")
    w_fo = wrap_builder_fn(base_builder, harness="research_loop_check", advisory_fn=bad_adv)
    res_fo = w_fo("BASE_PROMPT", ws2, "branch_0")
    assert [t for t, _ in seen_builder] == ["branch_0__design", "branch_0"]
    assert res_fo["harness_phases"]["advisory"]["status"] == "error_fail_open"
    assert "unavailable" in (ws2 / "scratch" / "pre_mcmc_advisory.md").read_text(encoding="utf-8").lower()

    # Cancellation during Phase 1 aborts immediately before advisory / Phase 2
    ev = threading.Event()
    seen_builder.clear()
    seen_adv.clear()

    def cancelling_builder(prompt: str, work_dir: Path, tag: str, *, cancel_event: threading.Event | None = None) -> dict[str, Any]:
        seen_builder.append((tag, prompt))
        if cancel_event is not None:
            cancel_event.set()
        return {"rc": 143, "cancelled": True, "reap_quiesced": True}

    ws3 = _seed_workspace(tmp_path / "cancel_ws")
    w_can = wrap_builder_fn(cancelling_builder, harness="research_loop_check", advisory_fn=adv_fn)
    res_can = w_can("BASE_PROMPT", ws3, "branch_0", cancel_event=ev)
    assert res_can["cancelled"] is True
    assert [t for t, _ in seen_builder] == ["branch_0__design"]
    assert seen_adv == []


def test_v5_cli_wires_builder_harness_and_advisory_ro(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ap = argparse.ArgumentParser()
    add_v5_cli_args(ap)
    parsed = ap.parse_args(["--pipeline", "v5", "--v5-builder-harness", "research_loop_check", "--v5-parallel-branches", "2"])
    assert parsed.v5_builder_harness == "research_loop_check"
    assert parsed.v5_builder_harness in HARNESS_MODES

    calls: list[dict[str, Any]] = []

    def fake_provider(provider: str, prompt: str, *, model: str, cwd: Path, cfg_dir: Path, log_path: Path, opts: Any) -> dict[str, Any]:
        calls.append({"provider": provider, "model": model, "read_only": opts.get("read_only"), "log": log_path.name, "prompt": prompt})
        return {"rc": 0, "timed_out": False, "final_text": "- Advisory OK"}

    import v3.v5_cli as v5_cli_mod

    monkeypatch.setattr(v5_cli_mod, "_run_provider_cli", fake_provider)
    args = argparse.Namespace(
        builder="claude", builder_model="claude-opus-5-5",
        critic="openai_api", critic_model="gpt-6.2-sol-healthcare", critic_fallback_model=None,
        idle_timeout=60, max_budget_usd=None,
        v5_parallel_branches=2, v5_builder_harness="research_loop_check",
    )
    builder_fn, _, _, _ = make_cli_agents(args, "STUDY_BRIEF", tmp_path / "logs", tmp_path / "state")
    assert accepts_kwarg(builder_fn, "cancel_event")

    ws = _seed_workspace(tmp_path / "app")
    res = builder_fn("STAGE2A_PROMPT", ws, "branch_1", cancel_event=threading.Event())
    assert res["rc"] == 0
    assert len(calls) == 3
    assert [c["provider"] for c in calls] == ["claude", "openai_api", "claude"]
    assert [c["read_only"] for c in calls] == [False, True, False]
    assert "Branch 1 lens" in calls[0]["prompt"]
    assert "scratch/pre_mcmc_advisory.md" in calls[2]["prompt"]
    assert (ws / "scratch" / "v5_quickstart.md").is_file()
    assert (ws / "scratch" / "data_dossier.md").is_file()
    assert "Advisory OK" in (ws / "scratch" / "pre_mcmc_advisory.md").read_text(encoding="utf-8")
    # write_quickstart_card standalone smoke
    qc = write_quickstart_card(ws)
    assert qc.is_file()


def test_v52b_codex_adversarial_regressions(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Regressions for all P1/P2/P3 findings from independent Codex gpt-6.3-astra review."""
    from v3.lib.research_builder import ReadOnlyMutationError, advisory_log_root, safe_log_slug
    from v3.schema import SchemaError
    import v3.v5_cli as v5_cli_mod

    # P1-1: Missing reap_quiesced on ANY phase must yield reap_quiesced=False (never coerce None -> True!)
    ws = _seed_workspace(tmp_path / "p1_reap")

    def base_missing_reap(prompt: str, work_dir: Path, tag: str, *, cancel_event: threading.Event | None = None) -> dict[str, Any]:
        return {"rc": 0, "cost_usd": 1.0}  # omits reap_quiesced!

    w_miss = wrap_builder_fn(
        base_missing_reap,
        harness="research_loop_check",
        advisory_fn=lambda p, wd, t, *, cancel_event=None: {"final_text": "- OK", "reap_quiesced": True, "cost_usd": 0.2},
    )
    res_m = w_miss("P", ws, "branch_0")
    assert res_m["reap_quiesced"] is False
    # P2-8: Advisory cost/time aggregated across all 3 phases
    assert res_m["cost_usd"] == pytest.approx(2.2)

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

    w_once = wrap_builder_fn(bad_inner, harness="quickstart")
    with pytest.raises(TypeError, match="internal error"):
        w_once("P", ws, "branch_0", cancel_event=threading.Event())
    assert invocations == 1

    # P2-2: Design-phase self_abstain=True returns immediately without calling advisory or Phase 2
    adv_called = 0

    def count_adv(*_a: Any, **_kw: Any) -> str:
        nonlocal adv_called
        adv_called += 1
        return "ok"

    w_abs = wrap_builder_fn(
        lambda p, wd, t, *, cancel_event=None: {"rc": 0, "self_abstain": True, "reap_quiesced": True},
        harness="research_loop_check",
        advisory_fn=count_adv,
    )
    r_abs = w_abs("P", ws, "branch_0")
    assert r_abs["self_abstain"] is True and adv_called == 0

    # P2-3: Relative work_dir does NOT create app/app/scratch/
    rel_ws = tmp_path / "rel_parent" / "app"
    _seed_workspace(rel_ws)
    monkeypatch.chdir(tmp_path / "rel_parent")
    w_rel = wrap_builder_fn(
        lambda p, wd, t, *, cancel_event=None: {"rc": 0, "reap_quiesced": True},
        harness="research_loop_check",
        advisory_fn=lambda p, wd, t: "- Check rel",
    )
    w_rel("P", Path("app"), "branch_0")
    assert (rel_ws / "scratch" / "pre_mcmc_advisory.md").is_file()
    assert not (rel_ws / "app").exists()

    # P2-4: Empty advisory output records empty_fail_open rather than fabricating NO_HIGH_LEVERAGE_FLAWS
    ws_emp = _seed_workspace(tmp_path / "p2_empty")
    w_emp = wrap_builder_fn(
        lambda p, wd, t, *, cancel_event=None: {"rc": 0, "reap_quiesced": True},
        harness="research_loop_check",
        advisory_fn=lambda p, wd, t: "   \n  ",
    )
    r_emp = w_emp("P", ws_emp, "branch_0")
    assert r_emp["harness_phases"]["advisory"]["status"] == "empty_fail_open"
    adv_txt = (ws_emp / "scratch" / "pre_mcmc_advisory.md").read_text(encoding="utf-8")
    assert "NO_HIGH_LEVERAGE_FLAWS" not in adv_txt and "empty output" in adv_txt.lower()

    # P2-5: ReadOnlyMutationError MUST propagate (never swallowed as fail-open!)
    ws_mut = _seed_workspace(tmp_path / "p2_mut")
    w_mut = wrap_builder_fn(
        lambda p, wd, t, *, cancel_event=None: {"rc": 0, "reap_quiesced": True},
        harness="research_loop_check",
        advisory_fn=lambda p, wd, t: (_ for _ in ()).throw(ReadOnlyMutationError("mutated model/x.py")),
    )
    with pytest.raises(ReadOnlyMutationError, match="mutated"):
        w_mut("P", ws_mut, "branch_0")

    # P1-2: Cancellation arriving during advisory suppresses writing scratch/pre_mcmc_advisory.md
    ws_can = _seed_workspace(tmp_path / "p1_adv_cancel")
    ev = threading.Event()

    def adv_sets_cancel(p: str, wd: Path, t: str, *, cancel_event: threading.Event | None = None) -> dict[str, Any]:
        if cancel_event is not None:
            cancel_event.set()
        return {"final_text": "stale", "cancelled": True, "reap_quiesced": True}

    w_ac = wrap_builder_fn(
        lambda p, wd, t, *, cancel_event=None: {"rc": 0, "reap_quiesced": True},
        harness="research_loop_check",
        advisory_fn=adv_sets_cancel,
    )
    r_ac = w_ac("P", ws_can, "branch_0", cancel_event=ev)
    assert r_ac["cancelled"] is True and r_ac["rc"] == 143 and r_ac["reap_quiesced"] is True
    assert not (ws_can / "scratch" / "pre_mcmc_advisory.md").exists()

    # P2-6 & P2-7 & P3-2: Advisory log stays outside work_dir when log_dir==app/v3_logs; slugs bounded & collision-free
    assert advisory_log_root(ws / "v3_logs", tmp_path / "st", ws) == (tmp_path / "st" / "advisory_logs")
    assert advisory_log_root(tmp_path / "ext_logs", tmp_path / "st", ws) == (tmp_path / "ext_logs")
    long_a, long_b = "branch_" + ("a" * 120) + "_1", "branch_" + ("a" * 120) + "_2"
    slug_a, slug_b = safe_log_slug(long_a), safe_log_slug(long_b)
    assert len(slug_a) <= 45 and slug_a != slug_b
    d1 = "sha256:0123456789abcdef00001111"
    d2 = "sha256:0123456789abcde000002222"
    assert safe_log_slug(d1) != safe_log_slug(d2) and len(safe_log_slug(d1)) == len("sha256_") + 16

    # P1-2 & P2-5 & P2-6 in v5_cli: advisory passes _V5_BRANCH_TOKEN (cancellable for Claude/Codex) & puts log outside app_dir
    seen_cli: list[dict[str, Any]] = []

    def fake_prov(provider: str, prompt: str, *, model: str, cwd: Path, cfg_dir: Path, log_path: Path, opts: Any) -> dict[str, Any]:
        seen_cli.append({"provider": provider, "log_path": log_path, "env": opts.get("extra_env") or {}})
        return {"rc": 0, "timed_out": False, "final_text": "- OK", "cost_usd": 0.15, "seconds": 3.0, "turns": 2}

    monkeypatch.setattr(v5_cli_mod, "_run_provider_cli", fake_prov)
    ns = argparse.Namespace(
        builder="claude", builder_model="claude-opus-5-5",
        critic="codex", critic_model="gpt-6.3-astra", critic_fallback_model=None,
        idle_timeout=60, max_budget_usd=None,
        v5_parallel_branches=1, v5_builder_harness="research_loop_check",
    )
    ws_cli = _seed_workspace(tmp_path / "cli_app")
    b_fn, _, _, _ = make_cli_agents(ns, "BRIEF", ws_cli / "v3_logs", tmp_path / "cli_state")
    b_res = b_fn("BASE", ws_cli, "branch_0", cancel_event=threading.Event())
    assert len(seen_cli) == 3
    adv_call = seen_cli[1]
    assert adv_call["provider"] == "codex"
    assert "_V5_BRANCH_TOKEN" in adv_call["env"]
    assert not adv_call["log_path"].resolve().is_relative_to(ws_cli.resolve())
    assert "advisory_advisory" not in adv_call["log_path"].name
    assert b_res["cost_usd"] == pytest.approx(0.45)

    # P3-1: Strict JSON rejects NaN, Infinity, overflowing float 1e999, and oversized int
    for bad_json in ("[NaN]", "[Infinity]", "[-Infinity]", "[1e999]", "[" + ("9" * 5000) + "]"):
        with pytest.raises(SchemaError):
            v5_cli_mod.extract_critic_findings_json(bad_json)

