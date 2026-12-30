"""Comprehensive tests for v5.1c: Stage-1 host sealing, DMB exporter, v5_cli & harbor_agent wiring.

100% synthetic, domain-free, deterministic, and fast. Runs cleanly under normal Python and `python -O`.
"""
from __future__ import annotations

import ast
import csv
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Mapping

import numpy as np
import pandas as pd
import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tests.test_arch_complexity_budgets import NEW_FILE_CEILINGS, count_long_code_lines, measure_source_metrics
from v3 import cli as v3_cli
from v3 import harbor_agent, v5_cli, v5_stage1
from v3.error_codes import CheckState, ClaimTier, FailureCode, StudyVerdict, Violation
from v3.schema import (
    SCHEMA_VERSION,
    EngineSpec,
    HypothesisRef,
    ManifestV2,
    ParameterSpec,
    SchemaError,
    TargetSpec,
)
from v3.v5_dmb_export import export_v5_to_dmb
from v3.v5_spec import load_v5_study_bundle
from v3.v5_stage1 import (
    build_stage1_acquisition_prompt,
    run_stage1_and_seal,
    seal_stage1_acquisition,
)
from v3.v5_workflow import V5Workflow, V5WorkflowConfig, WorkflowState


_LIVE_EV_CSV = (
    "parameter,value,low,high,unit,population,endpoint,follow_up_window,source_url_or_doi\n"
    "eff_live,0.40,0.30,0.50,proportion,general_cohort,primary_event,2_years,https://doi.org/10.1000/live.01\n"
)


def _write_stage1_staging(
    staging_dir: Path,
    *,
    obs_df: pd.DataFrame,
    proposal: Mapping[str, Any] | None = None,
    sources: Any = None,
    drivers: Mapping[str, pd.DataFrame] | None = None,
    extra_files: Mapping[str, str] | None = None,
    live_defaults: bool = False,
) -> Path:
    data_dir = staging_dir / "data_collected"
    data_dir.mkdir(parents=True, exist_ok=True)
    obs_df.to_csv(data_dir / "observations.csv", index=False)
    default_srcs = {
        "sources": [
            {
                "url": "https://example.org/registry/v1",
                "retrieval_note": "Downloaded table A1",
                **({"file": "observations.csv"} if live_defaults else {}),
            },
            {"citation": "Registry Statistical Annual 2025", "retrieval_note": "Extracted series"},
        ]
    }
    src_doc = sources if sources is not None else default_srcs
    (data_dir / "sources.json").write_text(json.dumps(src_doc, indent=2), encoding="utf-8")
    prop_doc = dict(proposal) if proposal is not None else {
        "targets": [c for c in obs_df.columns if c not in ("period", "stratum")],
        "scenarios": ["baseline", "arm_a"],
        "baseline_scenario": "baseline",
        "active_scenario": "arm_a",
        "claim_ids": ["c_epi", "c_cea"],
        "policy_claim_ids": ["c_cea"],
        "probe_levers": [["L1", "unit_cost"]],
        "periods_per_year": 1.0,
        "discount_rate": 0.03,
        "driver_mode": "frozen_at_origin",
    }
    (data_dir / "study_proposal.yaml").write_text(yaml.safe_dump(prop_doc, sort_keys=False), encoding="utf-8")
    if drivers:
        drv_dir = data_dir / "drivers"
        drv_dir.mkdir(exist_ok=True)
        for name, df in drivers.items():
            df.to_csv(drv_dir / f"{name}.csv", index=False)
    if live_defaults:
        ev_p = data_dir / "literature_evidence.csv"
        if not ev_p.exists():
            ev_p.write_text(_LIVE_EV_CSV, encoding="utf-8")
    if extra_files:
        for rel, content in extra_files.items():
            ep = data_dir / rel
            ep.parent.mkdir(parents=True, exist_ok=True)
            ep.write_text(content, encoding="utf-8")
    return staging_dir


_SERIES_MODEL_SRC = '''\
"""Synthetic deterministic model aligned to arbitrary integer origins for v5.1c E2E tests."""
from __future__ import annotations

import pandas as pd


def forecast_batch(draws, data, *, origin, horizon, scenarios, seeds, overrides=None):
    l_scale = (overrides.lever_scale or {}) if overrides else {}
    e_scale = (overrides.effect_scale or {}) if overrides else {}
    p_mult = (overrides.unit_price_mult or {}) if overrides else {}
    dt_scale = overrides.dt_scale if (overrides and overrides.dt_scale is not None) else 1.0
    sub_steps = max(1, int(round(4.0 / float(dt_scale))))
    rows = []
    for draw_id, row in draws.reset_index(drop=True).iterrows():
        rate = float(row["rate"])
        unit_p = float(row.get("unit_cost", 12.0))
        for sc in scenarios:
            cov_base = 0.0 if sc == "baseline" else 0.5
            cov = cov_base * float(l_scale.get("L1", 1.0))
            eff = 0.40 * float(e_scale.get("L1", 1.0))
            price = unit_p * float(p_mult.get("L1", 1.0))
            for seed in seeds:
                for step in range(1, int(horizon) + 1):
                    t_period = int(origin) + step
                    base_val = 100.0 + 10.0 * float(t_period)
                    adj = 1.0 - cov * eff
                    val = base_val * rate * adj
                    for _ in range(sub_steps):
                        val = float(val)
                    deaths = 0.05 * val
                    dalys = 10.0 * deaths
                    treated = 200.0 * cov
                    wasted = 20.0 * cov
                    billed = treated + wasted
                    rows.append({
                        "scenario": sc,
                        "draw_id": int(draw_id),
                        "seed": int(seed),
                        "period": t_period,
                        "cases": val,
                        "deaths": deaths,
                        "dalys": dalys,
                        "l1_treated": treated,
                        "l1_wasted": wasted,
                        "l1_billed": billed,
                        "l1_gross_cost": billed * price,
                        "min_state": max(0.0, val),
                    })
    return pd.DataFrame(rows)
'''


def _build_e2e_bundle(app_dir: Path, *, bad_posterior: bool = False) -> None:
    (app_dir / "model").mkdir(parents=True, exist_ok=True)
    (app_dir / "output").mkdir(parents=True, exist_ok=True)
    (app_dir / "model" / "__init__.py").write_text("", encoding="utf-8")
    (app_dir / "model" / "interface.py").write_text(_SERIES_MODEL_SRC, encoding="utf-8")
    rng = np.random.default_rng(2026)
    if bad_posterior:
        rate_arr = np.vstack([np.full((1, 80), v) + 0.01 * rng.normal(size=(1, 80)) for v in (0.3, 0.9, 1.5, 2.1)])
    else:
        phi = 0.25
        sd = 0.03
        innov = sd * np.sqrt(1.0 - phi * phi)
        rate_arr = np.zeros((4, 250), dtype=float)
        for c in range(4):
            x = rng.normal(1.0, sd)
            for t in range(250):
                x = 1.0 + phi * (x - 1.0) + rng.normal(0.0, innov)
                rate_arr[c, t] = x
        rate_arr = np.clip(rate_arr, 0.7, 1.3)
    uc_arr = np.full_like(rate_arr, 12.0) + 0.4 * rng.normal(size=rate_arr.shape)
    np.savez(
        app_dir / "output" / "posterior_H1.npz",
        rate=rate_arr,
        draw=np.arange(rate_arr.shape[1], dtype=np.int64),
        **{"operational_prior/unit_cost": uc_arr, "sample_stats/draws_ordered": np.array(True)},
    )
    manifest = ManifestV2(
        schema_version=SCHEMA_VERSION,
        active_hypotheses=(HypothesisRef("H1", 1.0, "output/posterior_H1.npz", inference_kind="mcmc"),),
        rejected_hypotheses=(),
        engine=EngineSpec("deterministic_ode", "fixed_dt", probe_replicates=1),
        targets=(
            TargetSpec("cases", "observable"),
            TargetSpec("deaths", "health_flow"),
            TargetSpec("dalys", "health_flow"),
            TargetSpec("l1_treated", "resource_flow", lever_id="L1", flow_role="treated"),
            TargetSpec("l1_wasted", "resource_flow", lever_id="L1", flow_role="wasted"),
            TargetSpec("l1_billed", "resource_flow", lever_id="L1", flow_role="billed"),
            TargetSpec("l1_gross_cost", "cost_flow", lever_id="L1", perspective="payer", cost_basis="gross_undiscounted"),
            TargetSpec("min_state", "conservation", conservation_role="min_state"),
        ),
        parameters=(
            ParameterSpec("rate", "calibrated", 0.1, 3.0),
            ParameterSpec("unit_cost", "operational_psa", 1.0, 50.0),
        ),
        contract_levers=("L1",),
    )
    (app_dir / "output" / "manifest.yaml").write_text(yaml.safe_dump(manifest.to_dict(), sort_keys=False), encoding="utf-8")


# ---------------------------------------------------------------------------
# 1. Stage-1 Prompt & Deterministic Host Sealing (Int Years & ISO YYYY-MM)
# ---------------------------------------------------------------------------


def test_stage1_prompt_compact_and_domain_free(tmp_path: Path) -> None:
    prompt = build_stage1_acquisition_prompt("Evaluate intervention impact on annual cases.", tmp_path / "stage")
    assert len(prompt.encode("utf-8")) <= 2500
    assert "v3.lib" not in prompt
    for req in ("observations.csv", "drivers/", "sources.json", "study_proposal.yaml", "frozen_at_origin", "realized_exogenous"):
        assert req in prompt


def test_seal_stage1_int_years_and_iso_months_stratified_with_scrubbing(tmp_path: Path) -> None:
    # A. Integer years unstratified (N=10 -> 6 train, 2 rolling, 2 holdout) + drivers + raw extra dump
    stg_a, app_a, state_a, vault_a = tmp_path / "stg_a", tmp_path / "app_a", tmp_path / "state_a", tmp_path / "vault_a"
    obs_int = pd.DataFrame({"period": list(range(2015, 2025)), "cases": [100.0 + 10.0 * i for i in range(10)]})
    drv_df = pd.DataFrame({"period": list(range(2015, 2027)), "temp": [20.0 + 0.5 * i for i in range(12)]})
    _write_stage1_staging(
        stg_a,
        obs_df=obs_int,
        drivers={"climate": drv_df},
        extra_files={"raw_secret_dump.csv": "period,cases\n2024,999999\n"},
    )
    spec_a = seal_stage1_acquisition(stg_a, app_a, state_a, vault_a)
    assert spec_a == state_a / "host_spec" / "v5_spec.yaml"
    assert spec_a.is_file()

    train_df = pd.read_csv(state_a / "host_spec" / "obs_train.csv")
    roll_df = pd.read_csv(state_a / "host_spec" / "obs_rolling.csv")
    hold_df = pd.read_csv(vault_a / "holdout.csv")
    vis_df = pd.read_csv(app_a / "data_collected" / "observations.csv")
    assert train_df["period"].tolist() == [2015, 2016, 2017, 2018, 2019, 2020]
    assert roll_df["period"].tolist() == [2021, 2022]
    assert hold_df["period"].tolist() == [2023, 2024]
    assert vis_df["period"].tolist() == [2015, 2016, 2017, 2018, 2019, 2020, 2021, 2022]
    assert max(vis_df["period"].tolist()) == 2022

    # Drivers strictly scrubbed <= holdout_origin (2022) in BOTH host_spec and app_dir
    for drv_p in (state_a / "host_spec" / "drivers" / "climate.csv", app_a / "data_collected" / "drivers" / "climate.csv"):
        d_sub = pd.read_csv(drv_p)
        assert max(d_sub["period"].tolist()) == 2022
        assert all(p <= 2022 for p in d_sub["period"].tolist())

    # Raw extra staging dump NEVER copied into visible app_dir/data_collected
    assert not (app_a / "data_collected" / "raw_secret_dump.csv").exists()
    receipt = json.loads((state_a / "stage1_seal_receipt.json").read_text(encoding="utf-8"))
    assert receipt["origin"] == 2020 and receipt["horizon"] == 2
    assert receipt["holdout_origin"] == 2022 and receipt["holdout_horizon"] == 2
    assert receipt["sha256"]["vault_holdout_csv"].startswith("sha256:")

    bundle_a = load_v5_study_bundle(spec_a, app_dir=app_a, state_dir=state_a)
    assert bundle_a.stage2a_config.origin == 2020
    assert bundle_a.stage2a_config.horizon == 2
    assert bundle_a.holdout_config.origin == 2022
    assert bundle_a.holdout_config.horizon == 2

    # B. ISO YYYY-MM stratified (N=8 months x 2 strata = 16 rows -> 4 train, 2 rolling, 2 holdout)
    stg_b, app_b, state_b, vault_b = tmp_path / "stg_b", tmp_path / "app_b", tmp_path / "state_b", tmp_path / "vault_b"
    months = [f"2023-{m:02d}" for m in range(1, 9)]
    rows_b = [
        {"period": mo, "stratum": st, "cases": 50.0 + idx * 3.0 + (5.0 if st == "north" else 0.0)}
        for idx, mo in enumerate(months)
        for st in ("north", "south")
    ]
    drv_iso = pd.DataFrame({"period": [f"2023-{m:02d}" for m in range(1, 12)], "index_x": list(range(1, 12))})
    _write_stage1_staging(
        stg_b,
        obs_df=pd.DataFrame(rows_b),
        proposal={
            "targets": ["cases"],
            "scenarios": ["baseline", "arm_a"],
            "baseline_scenario": "baseline",
            "active_scenario": "arm_a",
            "claim_ids": ["c1"],
            "policy_claim_ids": ["c1"],
            "probe_levers": ["L1"],
            "periods_per_year": 12.0,
            "discount_rate": 0.03,
            "driver_mode": "realized_exogenous",
            "allowed_realized_drivers": ["allowed_exo"],
            "policy_information_cutoff": "2023-06",
        },
        drivers={"allowed_exo": drv_iso, "frozen_exo": drv_iso},
    )
    spec_b = seal_stage1_acquisition(stg_b, app_b, state_b, vault_b)
    vis_b = pd.read_csv(app_b / "data_collected" / "observations.csv")
    hold_b = pd.read_csv(vault_b / "holdout.csv")
    assert sorted(vis_b["period"].unique().tolist()) == ["2023-01", "2023-02", "2023-03", "2023-04", "2023-05", "2023-06"]
    assert sorted(hold_b["period"].unique().tolist()) == ["2023-07", "2023-08"]
    # allowed_realized_drivers keeps future periods; unlisted driver scrubbed strictly <= 2023-06
    assert max(pd.read_csv(app_b / "data_collected" / "drivers" / "allowed_exo.csv")["period"]) == "2023-11"
    assert max(pd.read_csv(app_b / "data_collected" / "drivers" / "frozen_exo.csv")["period"]) == "2023-06"
    bundle_b = load_v5_study_bundle(spec_b, app_dir=app_b, state_dir=state_b)
    assert bundle_b.stage2a_config.origin == "2023-04"
    assert bundle_b.holdout_config.origin == "2023-06"
    assert bundle_b.holdout_config.policy_information_cutoff == "2023-06"


def test_run_stage1_and_seal_purges_staging_and_supports_prepared_intake(tmp_path: Path) -> None:
    obs_df = pd.DataFrame({"period": list(range(1, 11)), "cases": [100.0 + 10.0 * t for t in range(1, 11)]})
    # A. Live acquisition purges raw staging data after sealing
    app1, state1, vault1 = tmp_path / "live_app", tmp_path / "live_state", tmp_path / "live_vault"
    seen_prompt: list[str] = []

    def fake_acquire(prompt: str, staging_dir: Path) -> Mapping[str, Any]:
        seen_prompt.append(prompt)
        _write_stage1_staging(
            staging_dir,
            obs_df=obs_df,
            extra_files={"secret_post_holdout.txt": "period 10 value = 200.0\n"},
            live_defaults=True,
        )
        return {"rc": 0}

    spec1 = run_stage1_and_seal("Study brief A", app1, state1, vault1, acquire_fn=fake_acquire, prepared_intake=False)
    assert spec1.is_file() and len(seen_prompt) == 1
    staging_dir = state1 / "stage1_staging"
    remaining = sorted(p.relative_to(staging_dir).as_posix() for p in staging_dir.rglob("*"))
    assert remaining == ["stage1_seal_receipt.json"]
    audit = json.loads((staging_dir / "stage1_seal_receipt.json").read_text(encoding="utf-8"))
    assert audit["receipt_sha256"].startswith("sha256:")
    assert not any("200.0" in p.read_text(encoding="utf-8") for p in app1.rglob("*") if p.is_file())

    # 1b. Bounded 1-shot SchemaError repair recovers from enum typo, but NEVER retries symlink attacks
    app_r, state_r, vault_r = tmp_path / "rep_app", tmp_path / "rep_state", tmp_path / "rep_vault"
    rep_prompts: list[str] = []

    def typo_then_fix(prompt: str, staging_dir: Path) -> Mapping[str, Any]:
        rep_prompts.append(prompt)
        mode = "observed_exogenous" if len(rep_prompts) == 1 else "realized_exogenous"
        _write_stage1_staging(
            staging_dir,
            obs_df=obs_df,
            proposal={
                "targets": ["cases"], "scenarios": ["baseline"], "baseline_scenario": "baseline",
                "claim_ids": ["c1"], "policy_claim_ids": [], "probe_levers": [],
                "periods_per_year": 1.0, "discount_rate": 0.03, "driver_mode": mode,
            },
            live_defaults=True,
        )
        return {"rc": 0}

    spec_r = run_stage1_and_seal("Retry brief", app_r, state_r, vault_r, acquire_fn=typo_then_fix)
    assert spec_r.is_file() and len(rep_prompts) == 2
    assert "observed_exogenous" in rep_prompts[1] and "realized_exogenous" in rep_prompts[1]

    # Symlink error MUST fail closed immediately on attempt 0 (zero retry)
    sym_calls = 0

    def plant_sym(prompt: str, staging_dir: Path) -> Mapping[str, Any]:
        nonlocal sym_calls
        sym_calls += 1
        _write_stage1_staging(staging_dir, obs_df=obs_df, live_defaults=True)
        decoy = tmp_path / "s1_decoy.txt"
        decoy.write_text("x", encoding="utf-8")
        (staging_dir / "data_collected" / "bad_link").symlink_to(decoy)
        return {"rc": 0}

    with pytest.raises(SchemaError, match="Symlink"):
        run_stage1_and_seal("Sym brief", tmp_path / "sy_a", tmp_path / "sy_s", tmp_path / "sy_v", acquire_fn=plant_sym)
    assert sym_calls == 1

    # B. Prepared intake seals pre-existing local data WITHOUT invoking acquire_fn
    app2, state2, vault2 = tmp_path / "prep_app", tmp_path / "prep_state", tmp_path / "prep_vault"
    _write_stage1_staging(app2, obs_df=obs_df, extra_files={"unscrubbed.csv": "period,cases\n10,200.0\n"})
    called = False

    def must_not_run(p: str, d: Path) -> Mapping[str, Any]:
        nonlocal called
        called = True
        return {}

    spec2 = run_stage1_and_seal("Study brief B", app2, state2, vault2, acquire_fn=must_not_run, prepared_intake=True)
    assert called is False
    assert spec2.is_file()
    assert not (app2 / "data_collected" / "unscrubbed.csv").exists()
    vis2 = pd.read_csv(app2 / "data_collected" / "observations.csv")
    hold2 = pd.read_csv(vault2 / "holdout.csv")
    assert vis2["period"].tolist() == [1, 2, 3, 4, 5, 6, 7, 8]
    assert hold2["period"].tolist() == [9, 10]
    assert not list(state2.glob(".stage1_intake_*"))


def test_seal_stage1_fail_closed_rejections(tmp_path: Path) -> None:
    good_obs = pd.DataFrame({"period": [1, 2, 3, 4, 5, 6], "cases": [10.0, 20.0, 30.0, 40.0, 50.0, 60.0]})

    # 1. Missing/empty sources.json and entry without url/citation
    for idx, bad_src in enumerate(([], {"sources": []}, [{"retrieval_note": "no url"}])):
        stg = _write_stage1_staging(tmp_path / f"src_{idx}", obs_df=good_obs, sources=bad_src)
        with pytest.raises(SchemaError):
            seal_stage1_acquisition(stg, tmp_path / f"sa_{idx}", tmp_path / f"ss_{idx}", tmp_path / f"sv_{idx}")

    stg_miss = _write_stage1_staging(tmp_path / "src_miss", obs_df=good_obs)
    (stg_miss / "data_collected" / "sources.json").unlink()
    with pytest.raises(SchemaError):
        seal_stage1_acquisition(stg_miss, tmp_path / "ma", tmp_path / "ms", tmp_path / "mv")

    # 2. Duplicate (period, stratum) keys
    dup_obs = pd.DataFrame({"period": [1, 1, 2, 3, 4, 5], "stratum": ["a", "a", "a", "a", "a", "a"], "cases": [1, 2, 3, 4, 5, 6]})
    stg_dup = _write_stage1_staging(tmp_path / "dup", obs_df=dup_obs)
    with pytest.raises(SchemaError, match="Duplicate"):
        seal_stage1_acquisition(stg_dup, tmp_path / "da", tmp_path / "ds", tmp_path / "dv")

    # 3. Too few periods (< 5)
    short_obs = pd.DataFrame({"period": [1, 2, 3, 4], "cases": [10.0, 20.0, 30.0, 40.0]})
    stg_short = _write_stage1_staging(tmp_path / "short", obs_df=short_obs)
    with pytest.raises(SchemaError, match="at least 5"):
        seal_stage1_acquisition(stg_short, tmp_path / "sha", tmp_path / "shs", tmp_path / "shv")

    # 4. Symlinks in staging or vault
    stg_sym = _write_stage1_staging(tmp_path / "sym", obs_df=good_obs)
    ext = tmp_path / "external.txt"
    ext.write_text("hi", encoding="utf-8")
    (stg_sym / "data_collected" / "link.txt").symlink_to(ext)
    with pytest.raises(SchemaError, match="[Ss]ymlink"):
        seal_stage1_acquisition(stg_sym, tmp_path / "syma", tmp_path / "syms", tmp_path / "symv")

    stg_vsym = _write_stage1_staging(tmp_path / "vsym", obs_df=good_obs)
    bad_vault = tmp_path / "vault_with_link"
    bad_vault.mkdir()
    (bad_vault / "holdout.csv").symlink_to(ext)
    with pytest.raises(SchemaError, match="[Ss]ymlink"):
        seal_stage1_acquisition(stg_vsym, tmp_path / "vsa", tmp_path / "vss", bad_vault)

    # 5. Vault inside app_dir or state_dir
    stg_iso = _write_stage1_staging(tmp_path / "iso", obs_df=good_obs)
    app_i, state_i = tmp_path / "iso_app", tmp_path / "iso_state"
    with pytest.raises(SchemaError, match="physically outside"):
        seal_stage1_acquisition(stg_iso, app_i, state_i, app_i / "vault")
    with pytest.raises(SchemaError, match="physically outside"):
        seal_stage1_acquisition(stg_iso, app_i, state_i, state_i / "vault")


# ---------------------------------------------------------------------------
# 2. Full Stage-1 -> Real V5Workflow E2E + DMB Export + Subprocess reproduce.py
# ---------------------------------------------------------------------------


def test_stage1_to_real_v5_workflow_and_dmb_export_published(tmp_path: Path) -> None:
    app_dir, state_dir, vault_dir = tmp_path / "e2e_app", tmp_path / "e2e_state", tmp_path / "e2e_vault"
    # Secret marker value in holdout period 10 (distinct decimal so leakage check is exact)
    obs_df = pd.DataFrame({
        "period": list(range(1, 11)),
        "cases": [110.0, 120.0, 130.0, 140.0, 150.0, 160.0, 170.0, 180.0, 190.1234, 200.5678],
    })

    def acquire_fn(prompt: str, staging_dir: Path) -> Mapping[str, Any]:
        _write_stage1_staging(staging_dir, obs_df=obs_df, live_defaults=True)
        return {"rc": 0}

    spec_path = run_stage1_and_seal("E2E synthetic study.", app_dir, state_dir, vault_dir, acquire_fn=acquire_fn)
    bundle = load_v5_study_bundle(spec_path, app_dir=app_dir, state_dir=state_dir, is_deep=True, timeout_s=60)

    def real_builder(prompt: str, work_dir: Path, tag: str) -> Mapping[str, Any]:
        assert not (work_dir / "holdout.csv").exists()
        _build_e2e_bundle(work_dir, bad_posterior=False)
        return {"ok": True}

    def clean_pub(prompt: str, work_dir: Path) -> Mapping[str, Any]:
        (work_dir / "output" / "publication_brief.md").write_text(
            "# Published Study\nVerdict: {{R:decision:verdict}} | Holdout WAPE: {{R:holdout_wape}}\n",
            encoding="utf-8",
        )
        return {"ok": True}

    wf_cfg = V5WorkflowConfig(
        app_dir=app_dir,
        state_dir=state_dir,
        vault_dir=vault_dir,
        stage2a_config=bundle.stage2a_config,
        holdout_config=bundle.holdout_config,
        max_repair_rounds=0,
        parallel_branches=1,
        builder_family="anthropic",
        critic_family="openai",
        is_deep=True,
    )
    res = V5Workflow(
        wf_cfg, builder_fn=real_builder, critic_fn=lambda p, d, dg: [], publisher_fn=clean_pub, policy=bundle.policy
    ).run()
    assert res.final_state == WorkflowState.PUBLISHED
    assert res.decision.verdict == StudyVerdict.CERTIFIED

    iface_before = (app_dir / "model" / "interface.py").read_text(encoding="utf-8")
    exported = export_v5_to_dmb(app_dir, state_dir)
    assert exported["verdict"] == "CERTIFIED"
    assert (app_dir / "model" / "interface.py").read_text(encoding="utf-8") == iface_before

    # Verify output/answer.json
    answer = json.loads((app_dir / "output" / "answer.json").read_text(encoding="utf-8"))
    assert answer["pipeline"] == "v5"
    assert answer["final_state"] == "PUBLISHED"
    assert answer["verdict"] == "CERTIFIED"
    assert answer["committed_digest"].startswith("sha256:")
    assert answer["post_export_bundle_digest"].startswith("sha256:")
    # Issue #599: canonical host-authored model/reproduce.py leaves committed bundle digest unchanged!
    assert answer["post_export_bundle_digest"] == answer["committed_digest"]
    assert answer["claim_tiers"] == {"c_epi": "CERTIFIED", "c_cea": "CERTIFIED"}
    assert answer["holdout_metrics"]["holdout_looks"] == 1
    assert answer["holdout_metrics"]["wape"] is not None and answer["holdout_metrics"]["wape"] < 0.05
    assert answer["blocking_violations"] == []
    assert answer["open_pivotal_count"] == 0
    assert "baseline" in answer["scenarios"] and "arm_a" in answer["scenarios"]
    assert "cases" in answer["scenarios"]["arm_a"]
    assert answer["scenarios"]["arm_a"]["cases"]["point"] is not None
    assert "R:decision:verdict" in answer["host_numbers"]

    # Verify output/calibration_fit.csv (per-observation DMB contract, Issue #605) + output/calibration.json (aggregates)
    with (app_dir / "output" / "calibration_fit.csv").open("r", encoding="utf-8", newline="") as fh:
        cal_rows = list(csv.DictReader(fh))
        cal_cols = list(cal_rows[0].keys())
    assert cal_cols == [
        "split", "period", "stratum", "metric", "observed", "modeled", "ci_low", "ci_high"
    ]
    splits_seen = {(r["split"], r["metric"]) for r in cal_rows}
    for req_pair in (("train", "cases"), ("rolling", "cases"), ("holdout", "cases")):
        assert req_pair in splits_seen
    assert ("val", "cases") not in splits_seen
    cal_json = json.loads((app_dir / "output" / "calibration.json").read_text(encoding="utf-8"))
    assert {"train", "rolling", "holdout"} <= set(cal_json["splits"])

    # Verify output/report.md matches rendered brief with substituted tokens
    report_txt = (app_dir / "output" / "report.md").read_text(encoding="utf-8")
    assert "CERTIFIED" in report_txt and "{{R:" not in report_txt

    # Verify ZERO vault path leakage across all exported files, and ZERO vault holdout values in model/answer/scenarios/report
    for p in (
        app_dir / "output" / "answer.json",
        app_dir / "output" / "scenarios.csv",
        app_dir / "output" / "report.md",
        app_dir / "model" / "reproduce.py",
        app_dir / "model" / "_dmb_repro" / "repro_config.json",
    ):
        txt = p.read_text(encoding="utf-8")
        assert str(vault_dir) not in txt
        assert "200.5678" not in txt
        assert "190.1234" not in txt
    assert str(vault_dir) not in (app_dir / "output" / "calibration_fit.csv").read_text(encoding="utf-8")

    # Run model/reproduce.py in a subprocess after removing vault_dir to prove zero vault access!
    import shutil
    shutil.rmtree(vault_dir)
    env = {**os.environ, "PYTHONPATH": f"{REPO_ROOT}{os.pathsep}{os.environ.get('PYTHONPATH', '')}"}
    proc = subprocess.run(
        [sys.executable, str(app_dir / "model" / "reproduce.py")],
        cwd=str(app_dir), env=env, capture_output=True, text=True, timeout=60, check=False,
    )
    assert proc.returncode == 0, f"reproduce.py failed:\nstdout={proc.stdout}\nstderr={proc.stderr}"
    assert "[reproduce] ok" in proc.stdout


def test_dmb_export_blocked_run_and_symlink_refusal(tmp_path: Path) -> None:
    app_dir, state_dir, vault_dir = tmp_path / "blk_app", tmp_path / "blk_state", tmp_path / "blk_vault"
    obs_df = pd.DataFrame({"period": list(range(1, 11)), "cases": [100.0 + 10.0 * t for t in range(1, 11)]})
    spec_path = run_stage1_and_seal(
        "Blocked test.", app_dir, state_dir, vault_dir,
        acquire_fn=lambda p, d: (_write_stage1_staging(d, obs_df=obs_df, live_defaults=True), {"rc": 0})[1],
    )
    bundle = load_v5_study_bundle(spec_path, app_dir=app_dir, state_dir=state_dir, is_deep=True, timeout_s=60)
    wf_cfg = V5WorkflowConfig(
        app_dir=app_dir, state_dir=state_dir, vault_dir=vault_dir,
        stage2a_config=bundle.stage2a_config, holdout_config=bundle.holdout_config,
        max_repair_rounds=0, parallel_branches=1,
    )
    res = V5Workflow(
        wf_cfg,
        builder_fn=lambda p, d, t: (_build_e2e_bundle(d, bad_posterior=True), {"ok": True})[1],
        critic_fn=lambda p, d, dg: [],
    ).run()
    assert res.final_state == WorkflowState.BLOCKED

    exported = export_v5_to_dmb(app_dir, state_dir)
    assert exported["verdict"] == "BLOCKED"
    answer = json.loads((app_dir / "output" / "answer.json").read_text(encoding="utf-8"))
    assert answer["final_state"] == "BLOCKED"
    assert answer["verdict"] == "BLOCKED"
    assert len(answer["blocking_violations"]) >= 1
    assert answer["holdout_metrics"]["holdout_looks"] == 0
    assert "scenarios_note" in answer
    assert (app_dir / "output" / "scenarios.csv").read_text(encoding="utf-8").startswith("scenario,metric,target_id,")
    assert (app_dir / "output" / "calibration_fit.csv").is_file()
    report_md = (app_dir / "output" / "report.md").read_text(encoding="utf-8")
    assert "BLOCKED" in report_md and "POSTERIOR_RHAT_FAIL" in report_md

    # Symlink refusal on both inputs and outputs
    decoy = tmp_path / "decoy.txt"
    decoy.write_text("{}", encoding="utf-8")
    for rel in ("output/answer.json", "output/report.md", "output/calibration_fit.csv", "model/reproduce.py"):
        target = app_dir / rel
        target.unlink()
        target.symlink_to(decoy)
        with pytest.raises(SchemaError, match="symlink"):
            export_v5_to_dmb(app_dir, state_dir)
        target.unlink()


# ---------------------------------------------------------------------------
# 3. v5_cli Without --v5-spec (Stage-1 + Seal + V5Workflow + DMB Export)
# ---------------------------------------------------------------------------


def test_v5_cli_without_spec_runs_stage1_and_dmb_export(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    app_dir, state_dir, vault_dir = tmp_path / "cli_app", tmp_path / "cli_state", tmp_path / "cli_vault"
    instr = tmp_path / "instruction.md"
    instr.write_text("Synthetic bare policy brief with zero prebuilt spec.\n", encoding="utf-8")
    obs_df = pd.DataFrame({"period": list(range(1, 11)), "cases": [100.0 + 10.0 * t for t in range(1, 11)]})
    acq_calls: list[tuple[Path, Path, Path, str]] = []

    def fake_stage1_cli(provider: str, prompt: str, *, model: str, cwd: Path, cfg_dir: Path, log_path: Path, opts: Any) -> dict[str, Any]:
        tmp_env = Path(str((opts.get("extra_env") or {}).get("TMPDIR", "")))
        acq_calls.append((cwd, cfg_dir, log_path, str(tmp_env)))
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.write_text('{"raw_holdout_marker": 991.863}\n', encoding="utf-8")
        # Live regression (v5.1d): Claude Code creates symlinks in $TMPDIR/claude-*/tasks/*.output
        # and cfg_dir/debug/latest during background/subagent tasks; sealing must purge runtime dirs
        # safely without following symlinks and without failing _assert_no_symlinks_tree(vault_dir).
        task_dir = tmp_env / "claude-1000" / "tasks"
        task_dir.mkdir(parents=True, exist_ok=True)
        real_out = task_dir / "real_subagent.log"
        real_out.write_text("subagent raw log 991.863\n", encoding="utf-8")
        (task_dir / "aa39d85939e97ff49.output").symlink_to(real_out)
        (task_dir / "dangling.output").symlink_to(tmp_path / "does_not_exist.txt")
        dbg_dir = cfg_dir / "debug"
        dbg_dir.mkdir(parents=True, exist_ok=True)
        dbg_file = dbg_dir / "session.txt"
        dbg_file.write_text("debug session\n", encoding="utf-8")
        (dbg_dir / "latest").symlink_to(dbg_file)
        _write_stage1_staging(cwd, obs_df=obs_df, live_defaults=True)
        return {"rc": 0, "timed_out": False}

    def fake_make_agents(args: Any, instruction: str, log_dir: Path, s_dir: Path):
        return (
            lambda p, d, t: (_build_e2e_bundle(d, bad_posterior=False), {"ok": True})[1],
            lambda p, d, dg: [],
            lambda p, d: (
                (d / "output" / "publication_brief.md").write_text("Verdict: {{R:decision:verdict}}\n", encoding="utf-8"),
                {"ok": True},
            )[1],
            lambda p, d, dg: {"closures": [], "new_findings": []},
        )

    monkeypatch.setattr(v5_stage1, "_run_stage1_provider_cli", fake_stage1_cli)
    monkeypatch.setattr(v5_cli, "make_cli_agents", fake_make_agents)

    rc = v3_cli.main([
        "--pipeline", "v5",
        "--v5-dmb-export",
        "--v5-vault-dir", str(vault_dir),
        "--instruction-file", str(instr),
        "--app-dir", str(app_dir),
        "--state-dir", str(state_dir),
        "--builder", "claude",
        "--critic", "openai_api",
        "--mode", "deep",
    ])
    assert rc == 0
    assert len(acq_calls) == 1
    # P0 Regression 1: Stage-1 acquisition CLI log, cfg_dir, and TMPDIR MUST stay confined inside vault_dir,
    # and ephemeral runtime dirs (tmp/, cli_session/) MUST be purged immediately after CLI exit!
    _s1_cwd, s1_cfg, s1_log, s1_tmp = acq_calls[0]
    assert s1_log.resolve().is_relative_to((vault_dir / "_stage1_logs").resolve())
    assert s1_cfg.resolve().is_relative_to((vault_dir / "_stage1_logs").resolve())
    assert Path(s1_tmp).resolve().is_relative_to((vault_dir / "_stage1_logs").resolve())
    assert s1_log.is_file() and not s1_log.is_symlink()
    assert not s1_cfg.exists() and not s1_cfg.is_symlink()
    assert not Path(s1_tmp).exists() and not Path(s1_tmp).is_symlink()
    assert not any(p.name == "v5_stage1_acquire.jsonl" for p in app_dir.rglob("*"))
    assert not any(p.name == "v5_stage1_acquire.jsonl" for p in state_dir.rglob("*"))
    assert not any("991.863" in p.read_text(encoding="utf-8", errors="ignore") for p in app_dir.rglob("*") if p.is_file())
    assert (state_dir / "host_spec" / "v5_spec.yaml").is_file()
    assert (app_dir / "output" / "answer.json").is_file()
    assert (app_dir / "output" / "calibration_fit.csv").is_file()
    assert (app_dir / "output" / "report.md").is_file()
    assert (app_dir / "model" / "reproduce.py").is_file()
    wf_rcpt = json.loads((state_dir / "v5_workflow_receipt.json").read_text(encoding="utf-8"))
    assert wf_rcpt["dmb_export"]["answer_json"] == str(app_dir / "output" / "answer.json")

    # Also verify pre-planted symlinks at _stage1_logs / tmp / cli_session are rejected before CLI execution
    bad_vault = tmp_path / "bad_s1_vault"
    (bad_vault / "_stage1_logs").mkdir(parents=True, exist_ok=True)
    outside = tmp_path / "outside_dir"
    outside.mkdir()
    (bad_vault / "_stage1_logs" / "tmp").symlink_to(outside)
    ns = SimpleNamespace(builder="claude", builder_model="claude-opus-5-5", idle_timeout=60, max_budget_usd=None)
    acq_bad = v5_stage1.make_stage1_acquire_fn(ns, bad_vault)
    with pytest.raises(SchemaError, match="Symlink forbidden"):
        acq_bad("brief", tmp_path / "bad_stg")
    assert outside.is_dir()

    # Also test --prepared-intake with --pipeline v5 and omitted --v5-spec
    app_p, state_p, vault_p = tmp_path / "prep_cli_app", tmp_path / "prep_cli_state", tmp_path / "prep_cli_vault"
    _write_stage1_staging(app_p, obs_df=obs_df)
    rc_p = v3_cli.main([
        "--pipeline", "v5",
        "--prepared-intake",
        "--v5-dmb-export",
        "--v5-vault-dir", str(vault_p),
        "--instruction-file", str(instr),
        "--app-dir", str(app_p),
        "--state-dir", str(state_p),
        "--builder", "claude",
        "--critic", "openai_api",
        "--mode", "deep",
    ])
    assert rc_p == 0
    assert len(acq_calls) == 1  # prepared_intake did NOT call live Stage-1 CLI!
    assert json.loads((app_p / "output" / "answer.json").read_text(encoding="utf-8"))["verdict"] == "CERTIFIED"


# ---------------------------------------------------------------------------
# 4. harbor_agent Helpers, Options & Zone-A Architectural Ceilings
# ---------------------------------------------------------------------------


def test_harbor_agent_v5_helpers_and_options_contract(monkeypatch: pytest.MonkeyPatch) -> None:
    # Setup install command skips @openai/codex when neither builder nor critic is "codex"
    cmd_api = harbor_agent.build_setup_install_command("claude", "openai_api")
    assert "@openai/codex" not in cmd_api and "codex --version" not in cmd_api
    assert "claude --version" in cmd_api

    cmd_codex = harbor_agent.build_setup_install_command("claude", "codex")
    assert "@openai/codex" in cmd_codex and "codex --version" in cmd_codex and "claude --version" in cmd_codex

    cmd_both_api = harbor_agent.build_setup_install_command("openai_api", "openai_api")
    assert "@openai/codex" not in cmd_both_api and "bootstrap.sh" not in cmd_both_api

    # resolve_run_env checks OPENAI_API_KEY for openai_api
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    opts_v5 = SimpleNamespace(
        builder="claude", builder_model="claude-opus-5-5", critic="openai_api", critic_model="gpt-5.2",
        critic_fallback_model="", mode="deep", pipeline="v5", v5_spec=None, v5_parallel_branches=2,
        v5_dmb_export=True, consortium_boxloop=None, idle_timeout_s=480, exec_timeout_sec=7200,
        max_cal_repairs=2, max_verify_repairs=1, enable_stage2a5_mech_gate=True, export_docx=False,
        state_dir="/tmp/st", resume_from=None, prepared_intake=False,
    )
    with pytest.raises(RuntimeError, match="OPENAI_API_KEY"):
        harbor_agent.resolve_run_env(opts_v5, {"ANTHROPIC_API_KEY": "sk-ant-test"}, {})
    env_ok = harbor_agent.resolve_run_env(
        opts_v5, {"ANTHROPIC_API_KEY": "sk-ant-test", "OPENAI_API_KEY": "sk-openai-test"}, {}
    )
    assert env_ok["OPENAI_API_KEY"] == "sk-openai-test"

    # build_cli_command wires v5 flags cleanly
    cli_v5 = harbor_agent.build_cli_command(opts_v5, "/logs/v3_logs", "/logs/v3_run.log")
    assert "--pipeline v5" in cli_v5
    assert "--v5-parallel-branches 2" in cli_v5
    assert "--v5-dmb-export" in cli_v5
    assert "--v5-spec" not in cli_v5

    opts_v4 = SimpleNamespace(**{**opts_v5.__dict__, "pipeline": "v4", "v5_dmb_export": True})
    cli_v4 = harbor_agent.build_cli_command(opts_v4, "/logs/v3_logs", "/logs/v3_run.log")
    assert "--pipeline v5" not in cli_v4 and "--v5-dmb-export" not in cli_v4

    # Verify V3AgentOptions class fields in AST (works even when optional harbor package is not installed)
    src = (REPO_ROOT / "v3" / "harbor_agent.py").read_text(encoding="utf-8")
    tree = ast.parse(src, feature_version=(3, 10))
    opt_fields: dict[str, Any] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == "V3AgentOptions":
            for stmt in node.body:
                if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name) and isinstance(stmt.value, ast.Constant):
                    opt_fields[stmt.target.id] = stmt.value.value
    assert opt_fields["pipeline"] == "v4"
    assert opt_fields["v5_spec"] is None
    assert opt_fields["v5_parallel_branches"] == 2
    assert opt_fields["v5_dmb_export"] is True


def test_v51c_modules_zone_a_ceilings_py310_and_zero_domain_literals() -> None:
    forbidden_domain = re.compile(
        r"\b(?:polio|measles|covid|sars-cov|tuberculosis|malaria|dengue|hiv|hpv|ebola|cholera|"
        r"pakistan|afghanistan|england|wales|colombia|india|nigeria|ethiopia|brazil)\b",
        re.I,
    )
    caps = {
        "v3/v5_stage1.py": 5500,
        "v3/v5_dmb_export.py": 5500,
        "v3/v5_spec.py": 5500,
        "v3/v5_cli.py": 6480,
        "v3/harbor_agent.py": 6500,
    }
    for rel, ast_cap in caps.items():
        src = (REPO_ROOT / rel).read_text(encoding="utf-8")
        tree = ast.parse(src, filename=rel, feature_version=(3, 10))
        assert "from __future__ import annotations" in src
        assert forbidden_domain.search(src) is None, f"Domain literal in {rel}"
        assert count_long_code_lines(src, limit=140) == 0, f"Long code line in {rel}"
        m = measure_source_metrics(src, filename=rel, tree=tree)
        assert m["mod_ast"] <= ast_cap, f"{rel}: mod_ast={m['mod_ast']} > {ast_cap}"
        for k, ceil_v in NEW_FILE_CEILINGS.items():
            assert m[k] <= ceil_v, f"{rel}: {k}={m[k]} > {ceil_v}"


# ---------------------------------------------------------------------------
# 5. Security Audit Regressions (Codex P0/P1 Findings 1-5)
# ---------------------------------------------------------------------------


def test_p0_sources_json_sanitization_drops_extra_and_nested_keys(tmp_path: Path) -> None:
    """P0 Regression 2: arbitrary extra/nested fields in sources.json never leak into app_dir."""
    stg, app, state, vault = tmp_path / "stg", tmp_path / "app", tmp_path / "state", tmp_path / "vault"
    obs_df = pd.DataFrame({"period": [1, 2, 3, 4, 5, 6], "cases": [10.0, 20.0, 30.0, 40.0, 50.0, 991.863]})
    dirty_sources = {
        "sources": [
            {
                "url": "https://example.org/data",
                "title": "Public Series",
                "retrieval_note": "Fetched table",
                "extra_nested": {"period": 6, "cases": 991.863},
                "extra_scalar": "should_be_dropped",
                "sha256": 12345,  # non-string dropped
            }
        ],
        "records": [{"period": 6, "y": 991.863}],
        "holdout_dump": "secret_991.863",
    }
    _write_stage1_staging(stg, obs_df=obs_df, sources=dirty_sources)
    seal_stage1_acquisition(stg, app, state, vault)

    sanitized_txt = (app / "data_collected" / "sources.json").read_text(encoding="utf-8")
    assert "991.863" not in sanitized_txt
    assert "records" not in sanitized_txt
    assert "holdout_dump" not in sanitized_txt
    assert "extra_nested" not in sanitized_txt
    assert "extra_scalar" not in sanitized_txt
    parsed = json.loads(sanitized_txt)
    assert list(parsed.keys()) == ["sources"]
    # Issue #597: builder-visible sources.json keeps ONLY url/citation/sha256; full notes stay sealed in vault!
    assert parsed["sources"] == [{"url": "https://example.org/data"}]
    host_src = json.loads((vault / "sources_host.json").read_text(encoding="utf-8"))
    assert host_src["sources"] == [
        {"retrieval_note": "Fetched table", "title": "Public Series", "url": "https://example.org/data"}
    ]


def test_p1_prepared_intake_no_data_loss_no_double_slice_and_spec_conflict(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """P1 Regression 3: (a) vault write failure preserves app_dir/data_collected; (b) double-seal refused; (c) --v5-spec + --prepared-intake rejected."""
    obs_df = pd.DataFrame({"period": list(range(1, 11)), "cases": [100.0 + 10.0 * t for t in range(1, 11)]})

    # (a) Failed vault write MUST NOT wipe app_dir/data_collected
    app_f, state_f, vault_f = tmp_path / "fail_app", tmp_path / "fail_state", tmp_path / "fail_vault"
    _write_stage1_staging(app_f, obs_df=obs_df)
    orig_write = v5_stage1.write_text_atomic

    def boom_on_vault(path: Path, text: str) -> None:
        if Path(path).name == "holdout.csv":
            raise OSError("simulated vault write failure")
        orig_write(path, text)

    monkeypatch.setattr(v5_stage1, "write_text_atomic", boom_on_vault)
    with pytest.raises(OSError, match="simulated vault write failure"):
        run_stage1_and_seal("Brief", app_f, state_f, vault_f, prepared_intake=True)
    monkeypatch.setattr(v5_stage1, "write_text_atomic", orig_write)
    preserved = pd.read_csv(app_f / "data_collected" / "observations.csv")
    assert preserved["period"].tolist() == list(range(1, 11))

    # (b) Re-running run_stage1_and_seal(..., prepared_intake=True) MUST fail closed without double-slicing
    spec1 = run_stage1_and_seal("Brief", app_f, state_f, vault_f, prepared_intake=True)
    assert spec1.is_file()
    assert pd.read_csv(app_f / "data_collected" / "observations.csv")["period"].tolist() == list(range(1, 9))
    assert pd.read_csv(vault_f / "holdout.csv")["period"].tolist() == [9, 10]
    with pytest.raises(SchemaError, match="already sealed"):
        run_stage1_and_seal("Brief", app_f, state_f, vault_f, prepared_intake=True)
    assert pd.read_csv(app_f / "data_collected" / "observations.csv")["period"].tolist() == list(range(1, 9))
    assert pd.read_csv(vault_f / "holdout.csv")["period"].tolist() == [9, 10]

    # (c) Combining --v5-spec and --prepared-intake MUST fail closed
    instr = tmp_path / "brief.md"
    instr.write_text("Brief\n", encoding="utf-8")
    with pytest.raises(SchemaError, match="cannot be combined"):
        v5_stage1.resolve_or_acquire_v5_spec(
            SimpleNamespace(v5_spec=spec1, prepared_intake=True), "Brief", (app_f, app_f / "logs", state_f, vault_f)
        )
    with pytest.raises(SystemExit):
        v3_cli.main([
            "--pipeline", "v5",
            "--v5-spec", str(spec1),
            "--prepared-intake",
            "--state-dir", str(state_f),
            "--app-dir", str(app_f),
            "--instruction-file", str(instr),
        ])


def test_p1_dmb_export_ignores_stale_artifacts_on_blocked_and_verifies_published_digests(tmp_path: Path) -> None:
    """P1 Regression 4: BLOCKED export never leaks stale on-disk holdout/brief/scenarios; PUBLISHED checks digests."""
    app_dir, state_dir = tmp_path / "stale_app", tmp_path / "stale_state"
    out_dir = app_dir / "output"
    out_dir.mkdir(parents=True)
    state_dir.mkdir(parents=True)

    # Plant stale published artifacts from a prior run
    (out_dir / "host_decision.json").write_text(
        json.dumps({"schema_version": 2, "final_state": "PUBLISHED", "verdict": "CERTIFIED", "committed_digest": "sha256:old"}),
        encoding="utf-8",
    )
    (out_dir / "host_holdout_receipt.json").write_text(
        json.dumps({
            "committed_digest": "sha256:old",
            "holdout_looks": 1,
            "holdout_report": {"pooled_wape": 0.011, "coverage_95": 0.99, "per_target": {"cases": {"wape": 0.011, "n_rows": 2}}},
            "scenarios_sha256": "",
        }),
        encoding="utf-8",
    )
    (out_dir / "host_numbers.json").write_text(
        json.dumps({"R:meta:committed_digest": "sha256:old", "R:decision:verdict": "CERTIFIED", "R:holdout_wape": 0.011}),
        encoding="utf-8",
    )
    (out_dir / "scenarios.csv").write_text("scenario,target_id,point,ci_low,ci_high,units_or_kind\narm_a,cases,123,100,140,observable\n", encoding="utf-8")
    (out_dir / "publication_brief_rendered.md").write_text("# Study certified\nOld WAPE 0.011\n", encoding="utf-8")

    # (a) BLOCKED workflow_receipt MUST NOT leak ANY stale on-disk artifact
    blocked_wf = {
        "final_state": "BLOCKED",
        "holdout_receipt": None,
        "stage2a_receipt": {"train_report": {"n_rows": 4, "pooled_wape": 0.45, "per_target": {"cases": {"n_rows": 4, "wape": 0.45}}}},
        "decision": {
            "verdict": "WITHHELD",
            "committed_digest": "sha256:new_blocked",
            "claim_tiers": {"c_epi": "WITHHELD"},
            "blocking_violations": [{"code": "POSTERIOR_RHAT_FAIL", "subject": "rate", "detail": "rhat > 1.2"}],
            "open_pivotal_findings": [],
        },
    }
    export_v5_to_dmb(app_dir, state_dir, workflow_receipt=blocked_wf)
    ans = json.loads((out_dir / "answer.json").read_text(encoding="utf-8"))
    assert ans["final_state"] == "BLOCKED" and ans["verdict"] == "BLOCKED"
    assert ans["holdout_metrics"]["wape"] is None and ans["holdout_metrics"]["holdout_looks"] == 0
    assert ans["scenarios"] == {} and ans["host_numbers"] == {}
    assert "0.011" not in (out_dir / "report.md").read_text(encoding="utf-8")
    assert "Study certified" not in (out_dir / "report.md").read_text(encoding="utf-8")
    assert (out_dir / "scenarios.csv").read_text(encoding="utf-8").strip() == "scenario,metric,target_id,point,ci_low,ci_high,units_or_kind"
    cal_txt = (out_dir / "calibration_fit.csv").read_text(encoding="utf-8")
    assert "holdout," not in cal_txt
    cal_j = json.loads((out_dir / "calibration.json").read_text(encoding="utf-8"))
    assert "holdout" not in cal_j["splits"] and "train" in cal_j["splits"]

    # (b) PUBLISHED run with digest mismatch between host_decision.json and host_holdout_receipt.json MUST fail closed
    (out_dir / "host_decision.json").write_text(
        json.dumps({"schema_version": 2, "final_state": "PUBLISHED", "verdict": "CERTIFIED", "committed_digest": "sha256:new_pub"}),
        encoding="utf-8",
    )
    with pytest.raises(SchemaError, match="committed_digest"):
        export_v5_to_dmb(app_dir, state_dir, workflow_receipt={"final_state": "PUBLISHED"})

    # Also catch digest mismatch in host_numbers.json even if host_holdout_receipt.json matches
    (out_dir / "host_holdout_receipt.json").write_text(
        json.dumps({"committed_digest": "sha256:new_pub", "holdout_looks": 1, "holdout_report": {}}),
        encoding="utf-8",
    )
    with pytest.raises(SchemaError, match="R:meta:committed_digest"):
        export_v5_to_dmb(app_dir, state_dir, workflow_receipt={"final_state": "PUBLISHED"})


def test_p1_reproduce_py_standard_mode_flag_and_post_export_digest(tmp_path: Path) -> None:
    """P1 Regression 5: standard mode (is_deep=False) passes --standard in model/reproduce.py and exits 0."""
    from v3.host_cleanroom import compute_bundle_digest

    app_dir, state_dir = tmp_path / "std_app", tmp_path / "std_state"
    state_dir.mkdir(parents=True)
    _build_e2e_bundle(app_dir, bad_posterior=False)
    # Overwrite posterior with moderate ESS (~100: passes standard >= 50, FAILS deep >= 300!)
    rng = np.random.default_rng(7)
    rate_std = np.clip(1.0 + 0.03 * rng.normal(size=(4, 30)), 0.7, 1.3)
    uc_std = np.full_like(rate_std, 12.0) + 0.3 * rng.normal(size=rate_std.shape)
    np.savez(
        app_dir / "output" / "posterior_H1.npz",
        rate=rate_std,
        draw=np.arange(rate_std.shape[1], dtype=np.int64),
        **{"operational_prior/unit_cost": uc_std, "sample_stats/draws_ordered": np.array(True)},
    )
    pre_digest = compute_bundle_digest(app_dir)
    out_dir = app_dir / "output"
    (out_dir / "host_decision.json").write_text(
        json.dumps({
            "schema_version": 2, "final_state": "PUBLISHED", "verdict": "SCOPED",
            "committed_digest": pre_digest, "claim_tiers": {"c_epi": "DIRECTIONAL"},
            "blocking_violations": [], "open_pivotal_findings": [],
        }),
        encoding="utf-8",
    )
    (out_dir / "host_numbers.json").write_text(
        json.dumps({"R:meta:committed_digest": pre_digest, "R:decision:verdict": "SCOPED"}),
        encoding="utf-8",
    )
    (out_dir / "host_holdout_receipt.json").write_text(
        json.dumps({"committed_digest": pre_digest, "holdout_looks": 1, "holdout_report": {"pooled_wape": 0.04}}),
        encoding="utf-8",
    )
    (out_dir / "scenarios.csv").write_text("scenario,target_id,point,ci_low,ci_high,units_or_kind\nbaseline,cases,100,90,110,observable\n", encoding="utf-8")

    exported = export_v5_to_dmb(app_dir, state_dir, workflow_receipt={"final_state": "PUBLISHED", "is_deep": False})
    repro_src = (app_dir / "model" / "reproduce.py").read_text(encoding="utf-8")
    assert "'--standard'" in repro_src

    ans = json.loads((out_dir / "answer.json").read_text(encoding="utf-8"))
    post_digest = compute_bundle_digest(app_dir)
    assert ans["committed_digest"] == pre_digest
    assert ans["post_export_bundle_digest"] == post_digest
    assert exported["post_export_bundle_digest"] == post_digest
    # Issue #599: canonical host-authored model/reproduce.py does not alter committed bundle digest!
    assert post_digest == pre_digest

    env = {**os.environ, "PYTHONPATH": f"{REPO_ROOT}{os.pathsep}{os.environ.get('PYTHONPATH', '')}"}
    proc = subprocess.run(
        [sys.executable, str(app_dir / "model" / "reproduce.py")],
        cwd=str(app_dir), env=env, capture_output=True, text=True, timeout=60, check=False,
    )
    assert proc.returncode == 0, f"Standard-mode reproduce.py failed:\nstdout={proc.stdout}\nstderr={proc.stderr}"

