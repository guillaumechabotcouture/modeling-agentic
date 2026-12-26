"""M3.5 PR A tests: critic closure retry, host-exclusive sealed trials, and estimand_id token grammar."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from v3.decide import ExperimentEvidence, decide
from v3.error_codes import FailureCode, PolicyThresholds
from v3.host_confront import effective_trials, evaluate_trial_confrontation
from v3.host_ledger import merge_critic_closure
from v3.host_runner import Stage2aEvalConfig, _check_s2a_manifest
from v3.lib.research_builder import ReadOnlyMutationError
from v3.prompts import v5_templates
from v3.schema import (
    SCHEMA_VERSION,
    EngineSpec,
    EstimandSpec,
    HypothesisRef,
    ManifestV2,
    ParameterSpec,
    ReviewFinding,
    ReviewLedger,
    SchemaError,
    TargetSpec,
    TrialSpec,
)
from v3.v5_workflow import V5Workflow


def _minimal_manifest(
    *,
    estimands: tuple[EstimandSpec, ...] = (),
    trials: tuple[TrialSpec, ...] = (),
) -> ManifestV2:
    return ManifestV2(
        schema_version=SCHEMA_VERSION,
        active_hypotheses=(HypothesisRef("H1", 1.0, "output/posterior_H1.npz"),),
        rejected_hypotheses=(),
        engine=EngineSpec("deterministic_ode", "fixed_dt"),
        targets=(
            TargetSpec("cases", "health_flow", health_direction="burden", aggregation="sum", unit="count"),
        ),
        parameters=(ParameterSpec("rate_a", "calibrated", 0.0, 1.0),),
        estimands=estimands,
        trials=trials,
    )


def test_pr_a_closure_prompt_lists_all_finding_keys_and_stays_within_5kb() -> None:
    """Closure prompt explicitly enumerates all required ReviewFinding keys within the 5,000 B cap."""
    tpl_path = Path(__file__).resolve().parents[1] / "v3" / "prompts" / "v5_templates.py"
    assert len(tpl_path.read_bytes()) <= 5000
    closure_p = " ".join(v5_templates.V5_CRITIC_CLOSURE_PROMPT.split())
    for key in (
        "finding_id", "entity", "check", "impact", "remediation",
        "affected_claims", "explanation", "requested_evidence",
        "pivotal_direction|pivotal_magnitude|methodology_caveat|minor",
    ):
        assert key in closure_p, f"Missing required key {key!r} in V5_CRITIC_CLOSURE_PROMPT"
    assert "snake_case IDs for task outputs" in " ".join(v5_templates.V5_STAGE2A_BUILD_PROMPT.split())


def test_pr_a_critic_json_one_shot_retry_and_fail_closed_guards(tmp_path: Path) -> None:
    """1-shot retry recovers omitted affected_claims; 2x bad fails; digest/mutation errors never retry."""
    digest_a = "sha256:" + "a" * 64
    digest_b = "sha256:" + "b" * 64
    open_f = ReviewFinding(
        finding_id="F-01", entity="model", check="fit", impact="pivotal_magnitude",
        remediation="model", affected_claims=("c1",), explanation="drift", requested_evidence="refit",
        reviewer="openai_critic", reviewer_family="openai", artifact_digest=digest_a,
    )
    ledger_a = ReviewLedger(findings=(open_f,))

    # 1. Attempt 1 omits affected_claims on new_findings[0]; attempt 2 sees error and succeeds.
    prompts_seen: list[str] = []

    def _recovering_closure(prompt: str, work_dir: Path, digest: str) -> dict[str, Any]:
        prompts_seen.append(prompt)
        nf: dict[str, Any] = {
            "finding_id": "F-02", "entity": "denom", "check": "source",
            "impact": "methodology_caveat", "remediation": "model",
            "explanation": "static denom", "requested_evidence": "read file",
            "reviewer": "openai_critic", "reviewer_family": "openai",
            "artifact_digest": digest,
        }
        if len(prompts_seen) == 2:
            nf["affected_claims"] = ["c1"]
        return {
            "closures": [{"finding_id": "F-01", "resolution": "resolved", "evidence_note": "fixed"}],
            "new_findings": [nf],
        }

    merged = V5Workflow._call_critic_json(
        _recovering_closure, "base closure prompt", tmp_path, digest_b,
        lambda raw: merge_critic_closure(raw, ledger_a=ledger_a, committed_digest=digest_b, critic_family="openai"),
    )
    assert len(prompts_seen) == 2
    assert "PREVIOUS JSON FAILED SCHEMA VALIDATION" in prompts_seen[1]
    assert "affected_claims" in prompts_seen[1]
    assert "PREVIOUS REJECTED RESPONSE" in prompts_seen[1]
    assert "do NOT drop findings or change verdicts" in prompts_seen[1]
    assert {f.finding_id for f in merged.findings} == {"F-01", "F-02"}

    # 5. CLI failures / unquiesced reap_quiesced errors NEVER retry (Codex P1).
    cli_calls = 0

    def _cli_timeout_err(prompt: str, work_dir: Path, digest: str) -> Any:
        nonlocal cli_calls
        cli_calls += 1
        err = SchemaError("Critic CLI failed (rc=143, timed_out=True)")
        err.reap_quiesced = False  # type: ignore[attr-defined]
        raise err

    with pytest.raises(SchemaError, match="CLI failed"):
        V5Workflow._call_critic_json(_cli_timeout_err, "base", tmp_path, digest_b, lambda raw: raw)
    assert cli_calls == 1

    rt_calls = 0

    def _runtime_cli_err(prompt: str, work_dir: Path, digest: str) -> Any:
        nonlocal rt_calls
        rt_calls += 1
        raise RuntimeError("Critic CLI failed (rc=1, timed_out=False)")

    with pytest.raises(RuntimeError, match="CLI failed"):
        V5Workflow._call_critic_json(_runtime_cli_err, "base", tmp_path, digest_b, lambda raw: raw)
    assert rt_calls == 1

    # 2. Two consecutive malformed responses still fail closed.
    bad_calls = 0

    def _always_bad(prompt: str, work_dir: Path, digest: str) -> dict[str, Any]:
        nonlocal bad_calls
        bad_calls += 1
        return {"closures": [], "extra_bad": True}

    with pytest.raises(SchemaError):
        V5Workflow._call_critic_json(
            _always_bad, "base", tmp_path, digest_b,
            lambda raw: merge_critic_closure(raw, ledger_a=ledger_a, committed_digest=digest_b, critic_family="openai"),
        )
    assert bad_calls == 2

    # 3. ReadOnlyMutationError (subclass of SchemaError) must NEVER retry.
    mut_calls = 0

    def _mutating(prompt: str, work_dir: Path, digest: str) -> dict[str, Any]:
        nonlocal mut_calls
        mut_calls += 1
        raise ReadOnlyMutationError("mutated workspace")

    with pytest.raises(ReadOnlyMutationError):
        V5Workflow._call_critic_json(_mutating, "base", tmp_path, digest_b, lambda raw: raw)
    assert mut_calls == 1

    # 4. artifact_digest mismatch must NEVER retry.
    dig_calls = 0

    def _bad_digest(prompt: str, work_dir: Path, digest: str) -> dict[str, Any]:
        nonlocal dig_calls
        dig_calls += 1
        raise SchemaError("artifact_digest mismatch")

    with pytest.raises(SchemaError, match="artifact_digest"):
        V5Workflow._call_critic_json(_bad_digest, "base", tmp_path, digest_b, lambda raw: raw)
    assert dig_calls == 1


def test_pr_a_host_exclusive_sealed_trials_ignore_builder_aliases_and_fail_closed() -> None:
    """Host held-out TrialSpecs exclusively govern sealed confrontation while preserving visible/legacy checks."""
    est = EstimandSpec(
        estimand_id="inc_red_arm_a", target_id="cases", scenario="arm_a",
        reducer="sum", contrast="relative_reduction", comparator="baseline",
        period_start=2024, period_end=2024, unit="ratio",
    )
    host_ho = TrialSpec(
        trial_id="SiteK_RCT_2022", estimand_id="inc_red_arm_a", is_heldout=True,
        endpoint="inc_red_arm_a", unit="ratio", period_start=2024, period_end=2024,
        affected_claims=("c_policy",),
    )
    builder_alias = TrialSpec(
        trial_id="site_k_cluster_trial_2022", estimand_id="inc_red_arm_a", is_heldout=True,
        endpoint="clinical incidence", unit="ratio", affected_claims=("c_policy",),
    )
    builder_pub = TrialSpec(
        trial_id="Pub_Trial_2019", estimand_id="inc_red_arm_a", is_heldout=False,
        observed_point=0.25, observed_ci_low=0.10, observed_ci_high=0.40,
        source_ref="https://doi.org/10.1000/pub2019", unit="ratio",
        period_start=2024, period_end=2024, affected_claims=("c_policy",),
    )
    manifest = _minimal_manifest(estimands=(est,), trials=(builder_alias, builder_pub))

    kept, ignored = effective_trials((host_ho,), manifest.trials)
    assert [t.trial_id for t in kept] == ["SiteK_RCT_2022", "Pub_Trial_2019"]
    assert ignored == ("site_k_cluster_trial_2022",)

    # Build deterministic scenario draws (30% relative reduction in arm_a vs baseline)
    rows = []
    for d in range(8):
        rows.append({"scenario": "baseline", "draw_id": d, "seed": 0, "period": 2024, "cases": 100.0 + d})
        rows.append({"scenario": "arm_a", "draw_id": d, "seed": 0, "period": 2024, "cases": 70.0 + 0.7 * d})
    scen_df = pd.DataFrame(rows)
    sealed_rows = [{
        "trial_id": "SiteK_RCT_2022", "endpoint": "inc_red_arm_a",
        "observed_point": 0.12, "observed_ci_low": -0.04, "observed_ci_high": 0.26,
        "source_ref": "SiteK_Trial_2022", "unit": "ratio",
    }]

    # Confronts host sealed trial + builder published trial without crashing on builder alias!
    rep, viols = evaluate_trial_confrontation(
        scen_df, manifest, baseline_scenario="baseline",
        trial_specs=(host_ho,), trial_rows=sealed_rows, is_holdout=True, origin=2020,
    )
    assert rep["n_trials"] == 2
    assert rep["n_incomparable"] == 0
    assert rep["ignored_builder_heldout_trials"] == ["site_k_cluster_trial_2022"]
    assert any(r["trial_id"] == "SiteK_RCT_2022" and r["status"] == "contradicted" for r in rep["trials"])
    assert any(r["trial_id"] == "Pub_Trial_2019" and r["status"] == "consistent" for r in rep["trials"])
    assert not any(v.code == FailureCode.SCHEMA_VALIDATION_ERROR for v in viols)

    # Missing genuine host row still fails closed!
    with pytest.raises(SchemaError, match="Missing sealed trial row for 'SiteK_RCT_2022'"):
        evaluate_trial_confrontation(
            scen_df, manifest, baseline_scenario="baseline",
            trial_specs=(host_ho,), trial_rows=[], is_holdout=True, origin=2020,
        )

    # Legacy CSV-only mode (no host trial_specs): builder is_heldout trial is NOT ignored and fails closed if missing!
    with pytest.raises(SchemaError, match="Missing sealed trial row for 'site_k_cluster_trial_2022'"):
        evaluate_trial_confrontation(
            scen_df, manifest, baseline_scenario="baseline",
            trial_specs=(), trial_rows=sealed_rows, is_holdout=True, origin=2020,
        )

    # Same-ID redefinition by builder still emits SCHEMA_VALIDATION_ERROR!
    redef = TrialSpec(
        trial_id="SiteK_RCT_2022", estimand_id="inc_red_arm_a", is_heldout=True,
        endpoint="different_endpoint", unit="ratio",
    )
    _, r_viols = evaluate_trial_confrontation(
        scen_df, _minimal_manifest(estimands=(est,), trials=(redef,)),
        baseline_scenario="baseline", trial_specs=(host_ho,), trial_rows=sealed_rows, is_holdout=True, origin=2020,
    )
    assert any(v.code == FailureCode.SCHEMA_VALIDATION_ERROR and "cannot redefine host trial" in v.detail for v in r_viols)


def test_pr_a_stage2a_estimand_id_token_grammar_check() -> None:
    """Prose/pipe estimand_ids fail at Stage-2a while clean snake_case IDs pass and archived manifests stay loadable."""
    bad_e = EstimandSpec(
        estimand_id="P(interruption by end-2030) | arm_a", target_id="cases", scenario="arm_a",
        reducer="sum", contrast="level", period_start=2026, period_end=2030,
    )
    bad_brace = EstimandSpec(
        estimand_id="metric_{bad}", target_id="cases", scenario="arm_a",
        reducer="sum", contrast="level", period_start=2026, period_end=2030,
    )
    good_ids = (
        "cumulative_events_averted_arm_a",
        "rate_reduction_pct__arm_b",
        "Arm_A_Year3_cumulative_incidence_relative_reduction",
    )
    good_es = tuple(
        EstimandSpec(eid, "cases", "arm_a", "sum", "level", period_start=2026, period_end=2030)
        for eid in good_ids
    )
    cfg = Stage2aEvalConfig(origin=2024, horizon=6, holdout_origin=2025)

    # Archived manifests with prose IDs remain schema-loadable via ManifestV2, but fail Stage-2a check.
    bad_man = _minimal_manifest(estimands=(bad_e, bad_brace))
    viols, _ = _check_s2a_manifest(bad_man, cfg)
    assert any(v.code == FailureCode.SCHEMA_VALIDATION_ERROR and v.subject == "stage2a:estimands" for v in viols)

    # Clean IDs pass Stage-2a cleanly.
    good_man = _minimal_manifest(estimands=good_es)
    g_viols, _ = _check_s2a_manifest(good_man, cfg)
    assert g_viols == []


def test_pr_a_ro_runner_preserves_retry_logs_and_raises_runtime_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """_make_ro_runner preserves original log on retry (_r1.jsonl) and raises RuntimeError on CLI failure."""
    from types import SimpleNamespace
    import v3.v5_cli as v5_cli

    seen_logs: list[Path] = []
    seen_role_err: list[tuple[str, type[Exception]]] = []

    def _fake_cancellable(prov, prompt, work_dir, paths, opts, cancel_ev, role_err=("Builder", RuntimeError)):
        seen_logs.append(paths[1])
        seen_role_err.append(role_err)
        paths[1].write_text("attempt\n", encoding="utf-8")
        return {"rc": 0, "final_text": "[]"}

    monkeypatch.setattr(v5_cli, "_run_cancellable_builder", _fake_cancellable)
    args = SimpleNamespace(critic="openai_api", critic_model="gpt-6.2-sol-healthcare", idle_timeout=60)
    ro = v5_cli._make_ro_runner(args, "instr", tmp_path / "state", tmp_path / "logs")
    ro("critic_closure", "sha256:abcd", "p1", tmp_path / "app", "CriticClosure")
    ro("critic_closure", "sha256:abcd", "p2", tmp_path / "app", "CriticClosure")
    assert seen_logs[0].name == "v5_critic_closure_sha256_abcd.jsonl"
    assert seen_logs[1].name == "v5_critic_closure_sha256_abcd_r1.jsonl"
    assert seen_logs[0].read_text(encoding="utf-8") == "attempt\n"
    assert seen_role_err[0] == ("CriticClosure", RuntimeError)


def test_pr_a_retry_preserves_full_payload_above_1800_chars_and_extraction_raw_text(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Retry never truncates findings (>1800 chars), fails closed above 32 KiB, and preserves _ro_cb raw_response."""
    from types import SimpleNamespace
    import v3.v5_cli as v5_cli

    digest_a = "sha256:" + "a" * 64
    digest_b = "sha256:" + "b" * 64
    open_f = ReviewFinding(
        finding_id="F-01", entity="m", check="c", impact="pivotal_magnitude",
        remediation="model", affected_claims=("c1",), explanation="e", requested_evidence="r",
        reviewer="openai_critic", reviewer_family="openai", artifact_digest=digest_a,
    )
    ledger_a = ReviewLedger(findings=(open_f,))

    # 1. Rejected payload > 2400 chars preserves the very last finding_id in retry prompt (no silent truncation).
    seen_p: list[str] = []
    long_note = "x" * 2200

    def _long_cb(prompt: str, work_dir: Path, digest: str) -> dict[str, Any]:
        seen_p.append(prompt)
        nf: dict[str, Any] = {
            "finding_id": "F-TAIL-99", "entity": "denom", "check": "source",
            "impact": "methodology_caveat", "remediation": "model",
            "explanation": "tail finding", "requested_evidence": "fix",
            "reviewer": "openai_critic", "reviewer_family": "openai", "artifact_digest": digest,
        }
        if len(seen_p) == 2:
            nf["affected_claims"] = ["c1"]
        return {
            "closures": [{"finding_id": "F-01", "resolution": "resolved", "evidence_note": long_note}],
            "new_findings": [nf],
        }

    merged = V5Workflow._call_critic_json(
        _long_cb, "base", tmp_path, digest_b,
        lambda raw: merge_critic_closure(raw, ledger_a=ledger_a, committed_digest=digest_b, critic_family="openai"),
    )
    assert len(seen_p) == 2 and "F-TAIL-99" in seen_p[1] and long_note in seen_p[1]
    assert "F-TAIL-99" in {f.finding_id for f in merged.findings}

    # 2. Oversized (>32 KiB UTF-8, including multibyte chars) rejected payload fails closed instead of truncating.
    over_calls = 0

    def _huge_cb(prompt: str, work_dir: Path, digest: str) -> dict[str, Any]:
        nonlocal over_calls
        over_calls += 1
        return {"closures": [], "bad_key": "\u00e9" * 17000}

    with pytest.raises(SchemaError):
        V5Workflow._call_critic_json(
            _huge_cb, "base", tmp_path, digest_b,
            lambda raw: merge_critic_closure(raw, ledger_a=ledger_a, committed_digest=digest_b, critic_family="openai"),
        )
    assert over_calls == 1

    # 3. _ro_cb extraction failure (e.g., wrong top-level key 'findings') attaches raw_response to SchemaError.
    raw_prompts: list[str] = []
    bad_raw = json.dumps({
        "closures": [{"finding_id": "F-01", "resolution": "resolved", "evidence_note": "ok"}],
        "findings": [{"finding_id": "F-RAW-77"}],
    })
    good_raw = json.dumps({
        "closures": [{"finding_id": "F-01", "resolution": "resolved", "evidence_note": "ok"}],
        "new_findings": [],
    })

    def _fake_ro_runner(args, instr, st_dir, l_dir):
        def _ro(key, digest, prompt, work_dir, role, cancel_event=None):
            raw_prompts.append(prompt)
            return {"rc": 0, "final_text": bad_raw if len(raw_prompts) == 1 else good_raw}

        return _ro

    monkeypatch.setattr(v5_cli, "_make_ro_runner", _fake_ro_runner)
    args = SimpleNamespace(
        builder="claude", builder_model="claude-opus-5-6",
        critic="openai_api", critic_model="gpt-6.2-sol-healthcare",
        idle_timeout=60, max_budget_usd=None, v5_parallel_branches=1, v5_builder_harness="plain",
    )
    _, _, _, closure_cb = v5_cli.make_cli_agents(args, "instr", tmp_path / "logs", tmp_path / "state")
    with pytest.raises(SchemaError) as exc_info:
        closure_cb("direct", tmp_path, digest_b)
    assert getattr(exc_info.value, "raw_response", None) == bad_raw
    raw_prompts.clear()
    merged2 = V5Workflow._call_critic_json(
        closure_cb, "base", tmp_path, digest_b,
        lambda raw: merge_critic_closure(raw, ledger_a=ledger_a, committed_digest=digest_b, critic_family="openai"),
    )
    assert len(raw_prompts) == 2 and "F-RAW-77" in raw_prompts[1]
    assert len(merged2.closures) == 1


