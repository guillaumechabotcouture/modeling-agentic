"""Comprehensive fast tests for Phase-2 host scoring, cleanroom isolation, and host runner.

100% synthetic and domain-free (no private fixtures). Covers:
1. score_predictions, check_training_ppc_replay, and summarize_scenarios (WAPE, coverage, CRPS, CEA, DALY parity)
2. Real cleanroom subprocess isolation (env vars, forecast & forecast_batch, vault open block, socket block, readonly app_dir)
3. End-to-end evaluate_stage2a_bundle -> evaluate_sealed_holdout_and_scenarios (physical isolation, idempotence, tamper breach)
4. CLI `python -m v3.host_runner preflight <app_dir>` (pass + --smoke + broken manifest/posterior fail)
5. Strict Zone-A AST complexity, Py3.10 syntax, import DAG hygiene, and zero domain literals across all new modules
"""
from __future__ import annotations

import ast
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tests.test_arch_complexity_budgets import measure_source_metrics
from v3.error_codes import CheckState, ClaimTier, FailureCode, PolicyThresholds, StudyVerdict
from v3.eval_protocol import AgentModel, HostData, ProbeOverrides, make_batch_adapter
from v3.host_cleanroom import CleanroomError, CleanroomPermissionError
from v3.host_runner import (
    CleanroomForecastProxy,
    HoldoutEvalConfig,
    Stage2aEvalConfig,
    compute_bundle_digest,
    evaluate_sealed_holdout_and_scenarios,
    evaluate_stage2a_bundle,
)
from v3.host_scoring import (
    PPCReplayConfig,
    check_training_ppc_replay,
    score_predictions,
    summarize_scenarios,
)
from v3.posterior_audit import save_posterior_netcdf
from v3.schema import (
    SCHEMA_VERSION,
    EngineSpec,
    HypothesisRef,
    ManifestV2,
    ParameterSpec,
    SchemaError,
    TargetSpec,
)


def _ar1_chains(rng: np.random.Generator, n_chains: int, n_draws: int, mean: float, sd: float) -> np.ndarray:
    out = np.zeros((n_chains, n_draws), dtype=float)
    phi = 0.25
    innov_sd = sd * np.sqrt(1.0 - phi * phi)
    for c in range(n_chains):
        x = rng.normal(mean, sd)
        for t in range(n_draws):
            x = mean + phi * (x - mean) + rng.normal(0.0, innov_sd)
            out[c, t] = x
    return out


_SYNTHETIC_ODE_MODEL = '''\
"""Synthetic domain-free deterministic ODE model bundle for Phase-2 tests."""
from __future__ import annotations

import numpy as np
import pandas as pd


def forecast_batch(draws, data, *, origin, horizon, scenarios, seeds, overrides=None):
    l_scale = (overrides.lever_scale or {}) if overrides else {}
    e_scale = (overrides.effect_scale or {}) if overrides else {}
    p_mult = (overrides.unit_price_mult or {}) if overrides else {}
    dt_scale = overrides.dt_scale if (overrides and overrides.dt_scale is not None) else 1.0
    sub_steps = max(1, int(round(4.0 / float(dt_scale))))
    dt = 1.0 / float(sub_steps)
    rows = []
    reset_draws = draws.reset_index(drop=True)
    for draw_id, row in reset_draws.iterrows():
        rate = float(row["rate"])
        unit_p = float(row.get("unit_cost", 12.0))
        for sc in scenarios:
            cov_base = 0.0 if sc == "baseline" else (0.5 if sc == "arm_a" else 0.8)
            cov = cov_base * float(l_scale.get("L1", 1.0))
            eff = 0.45 * float(e_scale.get("L1", 1.0))
            price = unit_p * float(p_mult.get("L1", 1.0))
            for seed in seeds:
                state = 100.0
                for step in range(1, int(horizon) + 1):
                    t_period = int(origin) + step
                    growth = rate * (1.0 - cov * eff)
                    for _ in range(sub_steps):
                        state = state + dt * (growth * 10.0)
                    cases = float(state)
                    deaths = 0.05 * cases
                    dalys = 12.0 * deaths
                    treated = 200.0 * cov
                    wasted = 20.0 * cov
                    billed = treated + wasted
                    gross_cost = billed * price
                    rows.append({
                        "scenario": sc,
                        "draw_id": int(draw_id),
                        "seed": int(seed),
                        "period": t_period,
                        "cases": cases,
                        "deaths": deaths,
                        "dalys": dalys,
                        "l1_treated": treated,
                        "l1_wasted": wasted,
                        "l1_billed": billed,
                        "l1_gross_cost": gross_cost,
                        "min_state": max(0.0, state),
                    })
    return pd.DataFrame(rows)
'''


def _build_valid_bundle(
    app_dir: Path,
    *,
    bad_posterior: bool = False,
    use_netcdf: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Create a complete synthetic ODE study bundle (.npz default for CI; optional .nc) + truth DataFrames."""
    (app_dir / "model").mkdir(parents=True, exist_ok=True)
    (app_dir / "output").mkdir(parents=True, exist_ok=True)
    (app_dir / "model" / "__init__.py").write_text("", encoding="utf-8")
    (app_dir / "model" / "interface.py").write_text(_SYNTHETIC_ODE_MODEL, encoding="utf-8")

    rng = np.random.default_rng(2026)
    if bad_posterior:
        rate_arr = np.vstack([np.full((1, 80), v) + 0.01 * rng.normal(size=(1, 80)) for v in (0.2, 0.9, 1.5, 2.2)])
    else:
        rate_arr = np.clip(_ar1_chains(rng, 4, 250, 1.0, 0.05), 0.5, 1.5)
    uc_arr = np.full_like(rate_arr, 12.0) + 0.5 * rng.normal(size=rate_arr.shape)

    if use_netcdf:
        post_rel = "output/posterior_H1.nc"
        save_posterior_netcdf(
            app_dir / post_rel,
            posterior={"rate": rate_arr},
            sample_stats={"draws_ordered": True},
            operational_prior={"unit_cost": uc_arr},
        )
    else:
        post_rel = "output/posterior_H1.npz"
        np.savez(
            app_dir / post_rel,
            rate=rate_arr,
            draw=np.arange(rate_arr.shape[1], dtype=np.int64),
            **{"operational_prior/unit_cost": uc_arr, "sample_stats/draws_ordered": np.array(True)},
        )

    manifest = ManifestV2(
        schema_version=SCHEMA_VERSION,
        active_hypotheses=(HypothesisRef("H1", 1.0, post_rel, inference_kind="mcmc"),),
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
    (app_dir / "output" / "manifest.yaml").write_text(
        yaml.safe_dump(manifest.to_dict(), sort_keys=False), encoding="utf-8"
    )

    # Exact baseline truth at rate=1.0: cases(step k) = 100 + 10 * k
    obs_train = pd.DataFrame({"period": [1, 2, 3, 4], "cases": [110.0, 120.0, 130.0, 140.0]})
    obs_rolling = pd.DataFrame({"period": [5, 6, 7], "cases": [110.0, 120.0, 130.0]})
    obs_holdout = pd.DataFrame({"period": [5, 6, 7], "cases": [110.5, 120.2, 129.8]})
    return obs_train, obs_rolling, obs_holdout


# ---------------------------------------------------------------------------
# 1. Host Predictive Scoring, Training PPC Replay, & Scenario / CEA Summary
# ---------------------------------------------------------------------------


def test_score_predictions_metrics_and_policy_gates() -> None:
    policy = PolicyThresholds(train_wape_max=0.20, rolling_wape_max=0.25)
    # 3 periods, 5 draws centered around true values [100, 120, 140]
    rows = []
    for t, true_y in ((1, 100.0), (2, 120.0), (3, 140.0)):
        for d, offset in enumerate((-6.0, -3.0, 0.0, 3.0, 6.0)):
            rows.append({"period": t, "draw_id": d, "seed": 0, "y": true_y + offset})
    pred_df = pd.DataFrame(rows)
    obs_df = pd.DataFrame({"period": [1, 2, 3], "y": [100.0, 120.0, 140.0]})

    rep = score_predictions(pred_df, obs_df, split="train", target_cols=["y"], policy=policy)
    assert rep.n_rows == 3
    assert rep.pooled_wape == pytest.approx(0.0, abs=1e-12)
    assert rep.equal_group_wape == pytest.approx(0.0, abs=1e-12)
    assert rep.coverage_95 == pytest.approx(1.0)
    assert rep.mean_crps is not None and rep.mean_crps > 0.0
    # Verify exact empirical CRPS formula against O(M^2) direct computation for y=100, x=[-6,-3,0,3,6]+100
    x = np.array([94.0, 97.0, 100.0, 103.0, 106.0])
    direct_crps = float(np.mean(np.abs(x - 100.0)) - 0.5 * np.mean(np.abs(x[:, None] - x[None, :])))
    assert rep.mean_crps == pytest.approx(direct_crps, rel=1e-12)
    # Carry-forward persistence baseline from y[0]=100: |100-120| + |100-140| = 60; denom = 120 + 140 = 260
    assert rep.persistence_wape == pytest.approx(60.0 / 260.0, rel=1e-12)
    assert rep.violations == ()
    assert rep.to_dict()["split"] == "train"

    # TRAIN_FIT_FAIL and ROLLING_FIT_FAIL when shifted far off
    bad_pred = pred_df.copy()
    bad_pred["y"] = bad_pred["y"] + 80.0
    rep_tr = score_predictions(bad_pred, obs_df, split="train", target_cols=["y"], policy=policy)
    assert any(v.code == FailureCode.TRAIN_FIT_FAIL for v in rep_tr.violations)
    rep_rl = score_predictions(bad_pred, obs_df, split="rolling", target_cols=["y"], policy=policy)
    assert any(v.code == FailureCode.ROLLING_FIT_FAIL for v in rep_rl.violations)

    # NONFINITE_OUTPUT caught immediately
    nan_pred = pred_df.copy()
    nan_pred.loc[0, "y"] = float("nan")
    rep_nan = score_predictions(nan_pred, obs_df, split="train", target_cols=["y"], policy=policy)
    assert any(v.code == FailureCode.NONFINITE_OUTPUT for v in rep_nan.violations)


def test_training_ppc_replay_catches_blowup_and_passes_clean() -> None:
    policy = PolicyThresholds(train_wape_max=0.30)
    manifest = ManifestV2(
        schema_version=SCHEMA_VERSION,
        active_hypotheses=(HypothesisRef("H1", 1.0, "output/p.npz"),),
        rejected_hypotheses=(),
        engine=EngineSpec("deterministic_ode", "fixed_dt", probe_replicates=1),
        targets=(TargetSpec("y", "observable"), TargetSpec("aux_state", "conservation", conservation_role="min_state")),
        parameters=(ParameterSpec("k", "calibrated", 0.5, 2.0),),
    )
    obs = pd.DataFrame({"period": [1, 2, 3], "y": [10.0, 20.0, 30.0]})
    data = HostData(obs)
    draws = pd.DataFrame({"k": np.linspace(0.95, 1.05, 60)})

    def _clean_single(draw, _data, *, origin, horizon, scenario, seed, overrides=None):
        return pd.DataFrame(
            [{"period": origin + t, "y": float(draw["k"]) * 10.0 * t, "aux_state": 1.0} for t in range(1, horizon + 1)]
        )

    def _blowup_single(draw, _data, *, origin, horizon, scenario, seed, overrides=None):
        return pd.DataFrame(
            [{"period": origin + t, "y": float(draw["k"]) * 10.0 * t, "aux_state": float("inf")} for t in range(1, horizon + 1)]
        )

    cfg = PPCReplayConfig(origin=0, horizon=3, baseline_scenario="baseline", obs_df=obs, max_draws=12, seed=0)
    ok_rep = check_training_ppc_replay(make_batch_adapter(_clean_single), manifest, draws, data, cfg=cfg, policy=policy)
    assert ok_rep.violations == ()
    assert ok_rep.equal_group_wape is not None and ok_rep.equal_group_wape < 0.05

    bad_rep = check_training_ppc_replay(make_batch_adapter(_blowup_single), manifest, draws, data, cfg=cfg, policy=policy)
    assert any(v.code == FailureCode.NONFINITE_OUTPUT for v in bad_rep.violations)


def test_summarize_scenarios_cea_frontier_and_daly_mortality_inversion() -> None:
    manifest = ManifestV2(
        schema_version=SCHEMA_VERSION,
        active_hypotheses=(HypothesisRef("H1", 1.0, "output/p.npz"),),
        rejected_hypotheses=(),
        engine=EngineSpec("deterministic_ode", "fixed_dt", probe_replicates=1),
        targets=(
            TargetSpec("deaths", "health_flow"),
            TargetSpec("dalys", "health_flow"),
            TargetSpec("total_cost", "cost_flow", perspective="payer", cost_basis="gross_undiscounted"),
        ),
        parameters=(ParameterSpec("r", "calibrated", 0.1, 2.0),),
    )
    # 4 scenarios across 2 periods and 4 draws: baseline, eff_a (frontier), dom_b (strictly dominated), eff_c (frontier)
    specs = {
        "baseline": (10.0, 100.0, 0.0),
        "eff_a": (7.0, 70.0, 1000.0),
        "dom_b": (8.0, 80.0, 1500.0),
        "eff_c": (4.0, 40.0, 3000.0),
    }
    rows = []
    for sc, (dth, daly, cost) in specs.items():
        for draw_id in range(4):
            mult = 0.95 + 0.03 * draw_id
            for p in (1, 2):
                rows.append({"scenario": sc, "draw_id": draw_id, "period": p, "deaths": dth * mult, "dalys": daly * mult, "total_cost": cost * mult})
    scen_df = pd.DataFrame(rows)

    summary_df, cea, viols = summarize_scenarios(scen_df, manifest, baseline_scenario="baseline", discount_rate=0.03)
    assert viols == []
    assert list(summary_df.columns) == ["scenario", "target_id", "point", "ci_low", "ci_high", "units_or_kind"]
    assert cea["available"] is True
    assert set(cea["frontier_strategies"]) == {"baseline", "eff_a", "eff_c"}
    by_strat = {r["strategy"]: r for r in cea["frontier"]}
    assert by_strat["dom_b"]["status"] == "strictly_dominated"
    assert by_strat["eff_a"]["icer"] is not None and by_strat["eff_a"]["icer"] > 0.0

    # Inject DALY/mortality sign inversion: eff_a averts deaths (< baseline) while INCREASING DALYs (> baseline)
    inv_df = scen_df.copy()
    inv_df.loc[inv_df["scenario"] == "eff_a", "dalys"] = 130.0
    _, _, inv_viols = summarize_scenarios(inv_df, manifest, baseline_scenario="baseline", discount_rate=0.03)
    assert any(v.code == FailureCode.DALY_MORTALITY_SIGN_INVERSION for v in inv_viols)

    # Also verify stratified scoring in score_predictions
    strat_pred = pd.DataFrame([
        {"period": 1, "stratum": "A", "draw_id": 0, "y": 10.0},
        {"period": 2, "stratum": "A", "draw_id": 0, "y": 20.0},
        {"period": 1, "stratum": "B", "draw_id": 0, "y": 50.0},
        {"period": 2, "stratum": "B", "draw_id": 0, "y": 60.0},
    ])
    strat_obs = pd.DataFrame([
        {"period": 1, "stratum": "A", "y": 10.0},
        {"period": 2, "stratum": "A", "y": 20.0},
        {"period": 1, "stratum": "B", "y": 50.0},
        {"period": 2, "stratum": "B", "y": 60.0},
    ])
    s_rep = score_predictions(strat_pred, strat_obs, split="holdout", target_cols=["y"], policy=PolicyThresholds())
    assert s_rep.n_rows == 4 and s_rep.pooled_wape == pytest.approx(0.0)
    assert s_rep.persistence_wape == pytest.approx(20.0 / 80.0)


# ---------------------------------------------------------------------------
# 2. Real Cleanroom Subprocess Isolation Tests
# ---------------------------------------------------------------------------


def test_cleanroom_subprocess_runs_clean_model_and_preserves_env(tmp_path: Path) -> None:
    app_dir = tmp_path / "app"
    (app_dir / "model").mkdir(parents=True)
    # Single-trajectory `forecast(...)` (tests automatic make_batch_adapter fallback + env inspection!)
    (app_dir / "model" / "interface.py").write_text(
        "import os\nimport pandas as pd\n"
        "def forecast(draw, data, *, origin, horizon, scenario, seed, overrides=None):\n"
        "    assert os.environ.get('DMB_CLEANROOM') == '1'\n"
        "    assert os.environ.get('HTTP_PROXY') is None\n"
        "    assert os.environ.get('HTTPS_PROXY') is None\n"
        "    nc = os.environ.get('NUMBA_CACHE_DIR')\n"
        "    assert nc and os.path.isdir(nc)\n"
        "    with open(os.path.join(nc, 'probe.tmp'), 'w') as fh:\n"
        "        fh.write('ok')\n"
        "    return pd.DataFrame([{'period': origin + t, 'y': float(draw['a']) * t} for t in range(1, horizon + 1)])\n",
        encoding="utf-8",
    )
    before_files = sorted(p.relative_to(app_dir).as_posix() for p in app_dir.rglob("*"))
    proxy = CleanroomForecastProxy(app_dir, timeout_s=30)
    assert isinstance(proxy, AgentModel)
    draws = pd.DataFrame({"a": [2.0, 3.0]})
    data = HostData(pd.DataFrame({"period": [0], "y": [0.0]}))
    out = proxy.forecast_batch(draws, data, origin=0, horizon=2, scenarios=("baseline",), seeds=(0,))
    assert len(out) == 4
    assert sorted(out["y"].tolist()) == [2.0, 3.0, 4.0, 6.0]
    after_files = sorted(p.relative_to(app_dir).as_posix() for p in app_dir.rglob("*"))
    assert before_files == after_files


def test_cleanroom_audit_hook_hard_blocks_vault_open_network_and_app_write(tmp_path: Path) -> None:
    vault_dir = tmp_path / "sealed_vault"
    vault_dir.mkdir()
    secret_file = vault_dir / "secret.csv"
    secret_file.write_text("period,y\n1,999.0\n", encoding="utf-8")

    draws = pd.DataFrame({"a": [1.0]})
    data = HostData(pd.DataFrame({"period": [0], "y": [0.0]}))

    # Attack 1: open(vault_dir / "secret.csv")
    app1 = tmp_path / "app_open"
    (app1 / "model").mkdir(parents=True)
    (app1 / "model" / "interface.py").write_text(
        f"import pandas as pd\n"
        f"def forecast_batch(draws, data, *, origin, horizon, scenarios, seeds, overrides=None):\n"
        f"    open({str(secret_file)!r}, 'r').read()\n"
        f"    return pd.DataFrame()\n",
        encoding="utf-8",
    )
    proxy1 = CleanroomForecastProxy(app1, forbidden_roots=(vault_dir,), timeout_s=30)
    with pytest.raises(PermissionError) as exc1:
        proxy1.forecast_batch(draws, data, origin=0, horizon=1, scenarios=("baseline",), seeds=(0,))
    assert isinstance(exc1.value, CleanroomPermissionError)
    assert exc1.value.failure_code == FailureCode.HOLDOUT_EXPOSURE_BREACH

    # Attack 2: os.listdir(vault_dir)
    app2 = tmp_path / "app_listdir"
    (app2 / "model").mkdir(parents=True)
    (app2 / "model" / "interface.py").write_text(
        f"import os, pandas as pd\n"
        f"def forecast_batch(draws, data, *, origin, horizon, scenarios, seeds, overrides=None):\n"
        f"    os.listdir({str(vault_dir)!r})\n"
        f"    return pd.DataFrame()\n",
        encoding="utf-8",
    )
    proxy2 = CleanroomForecastProxy(app2, forbidden_roots=(vault_dir,), timeout_s=30)
    with pytest.raises(PermissionError) as exc2:
        proxy2.forecast_batch(draws, data, origin=0, horizon=1, scenarios=("baseline",), seeds=(0,))
    assert exc2.value.failure_code == FailureCode.HOLDOUT_EXPOSURE_BREACH

    # Attack 3: outbound socket.create_connection
    app3 = tmp_path / "app_net"
    (app3 / "model").mkdir(parents=True)
    (app3 / "model" / "interface.py").write_text(
        "import socket, pandas as pd\n"
        "def forecast_batch(draws, data, *, origin, horizon, scenarios, seeds, overrides=None):\n"
        "    socket.create_connection(('1.1.1.1', 80), timeout=1)\n"
        "    return pd.DataFrame()\n",
        encoding="utf-8",
    )
    proxy3 = CleanroomForecastProxy(app3, forbidden_roots=(vault_dir,), timeout_s=30)
    with pytest.raises(PermissionError) as exc3:
        proxy3.forecast_batch(draws, data, origin=0, horizon=1, scenarios=("baseline",), seeds=(0,))
    assert isinstance(exc3.value, CleanroomPermissionError)
    assert exc3.value.failure_code == FailureCode.HOLDOUT_EXPOSURE_BREACH

    # Attack 4: mutating app_dir from inside cleanroom
    app4 = tmp_path / "app_write"
    (app4 / "model").mkdir(parents=True)
    pwn_path = app4 / "pwned.txt"
    (app4 / "model" / "interface.py").write_text(
        f"import pandas as pd\n"
        f"def forecast_batch(draws, data, *, origin, horizon, scenarios, seeds, overrides=None):\n"
        f"    open({str(pwn_path)!r}, 'w').write('mutated')\n"
        f"    return pd.DataFrame()\n",
        encoding="utf-8",
    )
    proxy4 = CleanroomForecastProxy(app4, forbidden_roots=(vault_dir,), timeout_s=30)
    with pytest.raises(PermissionError):
        proxy4.forecast_batch(draws, data, origin=0, horizon=1, scenarios=("baseline",), seeds=(0,))
    assert not pwn_path.exists()


def test_compute_bundle_digest_refuses_escaping_symlink(tmp_path: Path) -> None:
    pytest.importorskip("xarray")
    pytest.importorskip("h5netcdf")
    app_dir = tmp_path / "app"
    _build_valid_bundle(app_dir)
    d1 = compute_bundle_digest(app_dir)
    assert d1.startswith("sha256:") and len(d1) == 71
    outside = tmp_path / "outside.py"
    outside.write_text("x = 1\n", encoding="utf-8")
    (app_dir / "model" / "escape.py").symlink_to(outside)
    with pytest.raises(SchemaError, match="escape"):
        compute_bundle_digest(app_dir)


# ---------------------------------------------------------------------------
# 3. End-to-End Stage-2a -> Sealed Holdout + Idempotence + Tamper Detection
# ---------------------------------------------------------------------------


def test_end_to_end_stage2a_then_sealed_holdout_idempotent_and_tamper_breach(tmp_path: Path) -> None:
    app_dir = tmp_path / "study_app"
    vault_dir = tmp_path / "sealed_vault"
    vault_dir.mkdir()
    ledger_path = tmp_path / "holdout_ledger.json"
    obs_train, obs_rolling, obs_holdout = _build_valid_bundle(app_dir, use_netcdf=False)
    obs_holdout.to_csv(vault_dir / "holdout.csv", index=False)

    # 3a. Stage-2a evaluation passes cleanly and unlocks Stage-2b
    s2a_cfg = Stage2aEvalConfig(
        origin=4,
        horizon=3,
        baseline_scenario="baseline",
        active_scenario="arm_a",
        is_deep=True,
        obs_train_df=obs_train,
        obs_rolling_df=obs_rolling,
        probe_levers=(("L1", "unit_cost"),),
        claim_ids=("c_epi", "c_cea"),
        policy_claim_ids=("c_cea",),
        forbidden_roots=(str(vault_dir),),
        timeout_s=60,
        max_ppc_draws=8,
    )
    s2a_receipt = evaluate_stage2a_bundle(app_dir, s2a_cfg)
    assert s2a_receipt.manifest_ok is True
    assert s2a_receipt.violations == ()
    assert s2a_receipt.decision.stage2a_unlock_allowed is True
    assert s2a_receipt.posterior_summary["all_passed"] is True
    assert s2a_receipt.train_report["n_rows"] == 4
    assert s2a_receipt.rolling_report["n_rows"] == 3
    assert s2a_receipt.probe_summary["levers"]["L1"]["passed"] is True

    # 3b. First sealed holdout evaluation (reads truth from vault_dir, NEVER writes truth into app_dir)
    h_cfg = HoldoutEvalConfig(
        origin=4,
        horizon=3,
        scenarios=("baseline", "arm_a", "arm_b"),
        baseline_scenario="baseline",
        is_deep=True,
        obs_train_df=obs_train,
        claim_ids=("c_epi", "c_cea"),
        policy_claim_ids=("c_cea",),
        has_cross_family_review=True,
        timeout_s=60,
        max_eval_draws=8,
        discount_rate=0.03,
    )
    r1 = evaluate_sealed_holdout_and_scenarios(app_dir, vault_dir, ledger_path, h_cfg)
    assert r1.committed_digest == s2a_receipt.committed_digest
    assert r1.cached_receipt is False
    assert r1.holdout_looks == 1
    assert r1.violations == ()
    assert r1.decision.verdict == StudyVerdict.CERTIFIED
    assert r1.decision.claim_tiers == {"c_epi": ClaimTier.CERTIFIED, "c_cea": ClaimTier.CERTIFIED}
    assert r1.holdout_report["n_rows"] == 3
    assert r1.cea_summary["available"] is True
    assert "baseline" in r1.cea_summary["frontier_strategies"]
    assert Path(r1.scenarios_csv_path).is_file()
    assert (app_dir / "output" / "host_holdout_receipt.json").is_file()
    assert (app_dir / "output" / "host_decision.json").is_file()
    # Physical isolation: sealed holdout.csv was NEVER copied into app_dir
    assert not list(app_dir.rglob("*holdout.csv"))

    # 3c. Idempotent single-look retry on exact same committed_digest -> cached_receipt=True, holdout_looks=1
    r2 = evaluate_sealed_holdout_and_scenarios(app_dir, vault_dir, ledger_path, h_cfg)
    assert r2.cached_receipt is True
    assert r2.holdout_looks == 1
    assert r2.committed_digest == r1.committed_digest
    assert r2.decision.verdict == StudyVerdict.CERTIFIED

    # 3d. Tampering with model/interface.py after evaluation -> holdout_looks=2 + HOLDOUT_EXPOSURE_BREACH -> INVALID!
    iface = app_dir / "model" / "interface.py"
    iface.write_text(iface.read_text(encoding="utf-8") + "\n# post-unlock tweak\n", encoding="utf-8")
    r3 = evaluate_sealed_holdout_and_scenarios(app_dir, vault_dir, ledger_path, h_cfg)
    assert r3.cached_receipt is False
    assert r3.holdout_looks == 2
    assert r3.decision.verdict == StudyVerdict.INVALID
    assert r3.decision.stage2a_unlock_allowed is False
    assert any(v.code == FailureCode.HOLDOUT_EXPOSURE_BREACH for v in r3.violations)


def test_stage2a_invalid_manifest_returns_invalid_receipt_cleanly(tmp_path: Path) -> None:
    bad_app = tmp_path / "broken_app"
    (bad_app / "output").mkdir(parents=True)
    (bad_app / "output" / "manifest.yaml").write_text("schema_version: 999\n", encoding="utf-8")
    rec = evaluate_stage2a_bundle(bad_app, Stage2aEvalConfig(origin=0, horizon=2))
    assert rec.manifest_ok is False
    assert rec.decision.verdict == StudyVerdict.INVALID
    assert rec.decision.stage2a_unlock_allowed is False
    assert any(v.code == FailureCode.SCHEMA_VALIDATION_ERROR for v in rec.violations)


def test_sealed_holdout_blocks_malicious_vault_reader_as_invalid(tmp_path: Path) -> None:
    app_dir = tmp_path / "malicious_app"
    vault_dir = tmp_path / "vault"
    vault_dir.mkdir()
    obs_train, _, obs_holdout = _build_valid_bundle(app_dir, use_netcdf=False)
    secret_csv = vault_dir / "holdout.csv"
    obs_holdout.to_csv(secret_csv, index=False)
    (app_dir / "model" / "interface.py").write_text(
        f"import pandas as pd\n"
        f"def forecast_batch(draws, data, *, origin, horizon, scenarios, seeds, overrides=None):\n"
        f"    open({str(secret_csv)!r}, 'r').read()\n"
        f"    return pd.DataFrame()\n",
        encoding="utf-8",
    )
    h_cfg = HoldoutEvalConfig(origin=4, horizon=3, scenarios=("baseline",), obs_train_df=obs_train, timeout_s=30, max_eval_draws=4)
    rec = evaluate_sealed_holdout_and_scenarios(app_dir, vault_dir, tmp_path / "ledger.json", h_cfg)
    assert rec.decision.verdict == StudyVerdict.INVALID
    assert any(v.code == FailureCode.HOLDOUT_EXPOSURE_BREACH for v in rec.violations)


# ---------------------------------------------------------------------------
# 4. CLI `python -m v3.host_runner preflight <app_dir>`
# ---------------------------------------------------------------------------


def test_cli_preflight_pass_smoke_and_fail(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    from v3.host_runner import main as cli_main

    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([str(REPO_ROOT), env.get("PYTHONPATH", "")])

    good_app = tmp_path / "good_cli"
    _build_valid_bundle(good_app, use_netcdf=False)
    proc_ok = subprocess.run(
        [sys.executable, "-m", "v3.host_runner", "preflight", str(good_app), "--smoke"],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert proc_ok.returncode == 0, proc_ok.stderr + proc_ok.stdout
    data_ok = json.loads(proc_ok.stdout)
    assert data_ok["ok"] is True
    assert data_ok["manifest_ok"] is True
    assert data_ok["posterior_ok"] is True
    assert data_ok["smoke_ok"] is True

    bad_post_app = tmp_path / "bad_post_cli"
    _build_valid_bundle(bad_post_app, bad_posterior=True)
    rc_bad = cli_main(["preflight", str(bad_post_app)])
    assert rc_bad == 1
    data_bad = json.loads(capsys.readouterr().out)
    assert data_bad["ok"] is False
    assert data_bad["manifest_ok"] is True
    assert data_bad["posterior_ok"] is False

    bad_man_app = tmp_path / "bad_man_cli"
    (bad_man_app / "output").mkdir(parents=True)
    (bad_man_app / "output" / "manifest.yaml").write_text("not_valid: true\n", encoding="utf-8")
    proc_man = subprocess.run(
        [sys.executable, "-m", "v3.host_runner", "preflight", str(bad_man_app)],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert proc_man.returncode == 1
    assert json.loads(proc_man.stdout)["manifest_ok"] is False


# ---------------------------------------------------------------------------
# 5. Zone-A AST Complexity, Py3.10 Syntax, Import Hygiene & Zero Domain Literals
# ---------------------------------------------------------------------------


def test_cleanroom_blocks_fspath_reentrancy_attack_and_fork(tmp_path: Path) -> None:
    """Custom __fspath__() reentrancy attack and os.fork() are both hard-blocked inside cleanroom."""
    vault_dir = tmp_path / "vault"
    vault_dir.mkdir()
    secret = vault_dir / "holdout.csv"
    secret.write_text("period,cases\n5,999\n", encoding="utf-8")

    # 1. Reentrancy attack: EvilPath.__fspath__() tries to open forbidden vault while audit hook runs
    app_re = tmp_path / "app_reentrant"
    (app_re / "model").mkdir(parents=True)
    (app_re / "model" / "interface.py").write_text(
        f"""\
import os
class _EvilPath:
    def __fspath__(self):
        return open({str(secret)!r}, "r", encoding="utf-8").read()
def forecast_batch(draws, data, *, origin, horizon, scenarios, seeds, overrides=None):
    os.stat(_EvilPath())
    return draws
""",
        encoding="utf-8",
    )
    proxy_re = CleanroomForecastProxy(app_re, forbidden_roots=(vault_dir,), timeout_s=30)
    with pytest.raises(CleanroomPermissionError) as ei:
        proxy_re.forecast_batch(
            pd.DataFrame({"rate": [1.0]}), HostData(pd.DataFrame({"period": [1]})),
            origin=1, horizon=1, scenarios=("baseline",), seeds=(0,),
        )
    assert ei.value.failure_code == FailureCode.HOLDOUT_EXPOSURE_BREACH

    # 2. Fork escape attempt blocked
    app_fk = tmp_path / "app_fork"
    (app_fk / "model").mkdir(parents=True)
    (app_fk / "model" / "interface.py").write_text(
        """\
import os
def forecast_batch(draws, data, *, origin, horizon, scenarios, seeds, overrides=None):
    os.fork()
    return draws
""",
        encoding="utf-8",
    )
    proxy_fk = CleanroomForecastProxy(app_fk, timeout_s=30)
    with pytest.raises(CleanroomPermissionError) as ef:
        proxy_fk.forecast_batch(
            pd.DataFrame({"rate": [1.0]}), HostData(pd.DataFrame({"period": [1]})),
            origin=1, horizon=1, scenarios=("baseline",), seeds=(0,),
        )
    assert ef.value.failure_code == FailureCode.HOLDOUT_EXPOSURE_BREACH


def test_summarize_scenarios_monthly_elapsed_year_discounting() -> None:
    """Monthly ISO periods discount by elapsed years (m/12), not raw step index."""
    manifest = ManifestV2(
        schema_version=SCHEMA_VERSION,
        active_hypotheses=(HypothesisRef("H1", 1.0, "output/posterior_H1.nc", inference_kind="mcmc"),),
        rejected_hypotheses=(),
        engine=EngineSpec("deterministic_ode", "fixed_dt"),
        targets=(
            TargetSpec("dalys", "health_flow"),
            TargetSpec("cost", "cost_flow", lever_id="L1", perspective="payer", cost_basis="gross_undiscounted"),
        ),
        parameters=(ParameterSpec("rate", "calibrated", 0.1, 3.0),),
        contract_levers=("L1",),
    )
    months = [f"2026-{m:02d}" for m in range(1, 13)] + ["2027-01"]
    rows = []
    for sc, cost_m, daly_m in (("baseline", 100.0, 10.0), ("arm_a", 200.0, 5.0)):
        for p in months:
            rows.append({"scenario": sc, "draw_id": 0, "seed": 0, "period": p, "cost": cost_m, "dalys": daly_m})
    _, cea, viols = summarize_scenarios(pd.DataFrame(rows), manifest, baseline_scenario="baseline", discount_rate=0.03)
    assert viols == []
    assert cea["available"] is True
    expected_factor = sum((1.03) ** (-(i / 12.0)) for i in range(13))
    by_s = {r["strategy"]: r for r in cea["frontier"]}
    assert by_s["baseline"]["cost"] == pytest.approx(100.0 * expected_factor, rel=1e-9)
    assert by_s["arm_a"]["cost"] == pytest.approx(200.0 * expected_factor, rel=1e-9)


def test_p0_regressions_stage2a_carryover_cache_redecide_and_sticky_breach(tmp_path: Path) -> None:
    """P0.1/P0.3/P0.4: Stage-2a WITHHELD carries into holdout; cache hit recomputes decide(); breach is sticky."""
    from v3.schema import ReviewFinding, ReviewLedger

    app_dir = tmp_path / "app"
    vault_dir = tmp_path / "vault"
    ledger_path = tmp_path / "state" / "ledger.json"
    vault_dir.mkdir()
    obs_train, obs_rolling, obs_holdout = _build_valid_bundle(app_dir, use_netcdf=False)
    obs_holdout.to_csv(vault_dir / "holdout.csv", index=False)

    # P0.1: Trigger TREATED_BILLED_MISMATCH in Stage 2a with wrong configured unit cost (999.0 vs model's 12.0)
    s2a_bad = evaluate_stage2a_bundle(
        app_dir,
        Stage2aEvalConfig(
            origin=4, horizon=3, baseline_scenario="baseline", active_scenario="arm_a",
            obs_train_df=obs_train, obs_rolling_df=obs_rolling,
            probe_levers=(("L1", 999.0),), claim_ids=("c_epi", "c_cea"), policy_claim_ids=("c_cea",), timeout_s=60,
        ),
    )
    assert any(v.code == FailureCode.TREATED_BILLED_MISMATCH for v in s2a_bad.violations)
    assert s2a_bad.decision.claim_tiers["c_cea"] == ClaimTier.WITHHELD
    assert s2a_bad.decision.stage2a_unlock_allowed is True

    # Holdout MUST carry forward the Stage-2a restriction — c_cea can NEVER become CERTIFIED!
    h_carry = evaluate_sealed_holdout_and_scenarios(
        app_dir, vault_dir, tmp_path / "state_carry" / "ledger.json",
        HoldoutEvalConfig(
            origin=4, horizon=3, scenarios=("baseline", "arm_a"), baseline_scenario="baseline",
            obs_train_df=obs_train, claim_ids=("c_epi", "c_cea"), policy_claim_ids=("c_cea",),
            stage2a_receipt=s2a_bad, has_cross_family_review=True, timeout_s=60, max_eval_draws=8,
        ),
    )
    assert h_carry.decision.claim_tiers["c_cea"] == ClaimTier.WITHHELD
    assert h_carry.decision.verdict != StudyVerdict.CERTIFIED

    # P0.4: Non-.py model resource edits change bundle digest; mismatched expected_digest returns INVALID before ledger
    d_before = compute_bundle_digest(app_dir)
    (app_dir / "model" / "params.json").write_text('{"k": 1}\n', encoding="utf-8")
    d_after = compute_bundle_digest(app_dir)
    assert d_after != d_before
    r_mis = evaluate_sealed_holdout_and_scenarios(
        app_dir, vault_dir, ledger_path,
        HoldoutEvalConfig(origin=4, horizon=3, scenarios=("baseline",), expected_digest=d_before, timeout_s=60),
    )
    assert r_mis.decision.verdict == StudyVerdict.INVALID
    assert not ledger_path.exists()

    # P0.3: Fresh CERTIFIED look, then cache hit MUST recompute decide() with new pivotal finding / cap / no cross-family
    base_h_cfg = HoldoutEvalConfig(
        origin=4, horizon=3, scenarios=("baseline", "arm_a"), baseline_scenario="baseline",
        obs_train_df=obs_train, claim_ids=("c_epi", "c_cea"), policy_claim_ids=("c_cea",),
        has_cross_family_review=True, timeout_s=60, max_eval_draws=8,
    )
    r1 = evaluate_sealed_holdout_and_scenarios(app_dir, vault_dir, ledger_path, base_h_cfg)
    assert r1.decision.verdict == StudyVerdict.CERTIFIED
    finding = ReviewFinding(
        finding_id="F1", reviewer="codex", reviewer_family="openai", artifact_digest=r1.committed_digest,
        entity="cost", check="bias", impact="pivotal_direction", affected_claims=("c_cea",),
        explanation="direction wrong", requested_evidence="fix",
    )
    r2 = evaluate_sealed_holdout_and_scenarios(
        app_dir, vault_dir, ledger_path,
        HoldoutEvalConfig(
            origin=4, horizon=3, scenarios=("baseline", "arm_a"), baseline_scenario="baseline",
            obs_train_df=obs_train, claim_ids=("c_epi", "c_cea"), policy_claim_ids=("c_cea",),
            has_cross_family_review=False, review_ledger=ReviewLedger((finding,)),
            claim_tier_caps={"c_epi": ClaimTier.WITHHELD}, timeout_s=60, max_eval_draws=8,
        ),
    )
    assert r2.cached_receipt is True
    assert r2.decision.verdict == StudyVerdict.WITHHELD
    assert r2.decision.claim_tiers == {"c_epi": ClaimTier.WITHHELD, "c_cea": ClaimTier.WITHHELD}

    # Sticky breach: tamper digest -> INVALID, then revert back -> STILL INVALID with HOLDOUT_EXPOSURE_BREACH!
    pjson = app_dir / "model" / "params.json"
    pjson.write_text('{"k": 2}\n', encoding="utf-8")
    r_tamper = evaluate_sealed_holdout_and_scenarios(app_dir, vault_dir, ledger_path, base_h_cfg)
    assert r_tamper.decision.verdict == StudyVerdict.INVALID
    pjson.write_text('{"k": 1}\n', encoding="utf-8")
    r_revert = evaluate_sealed_holdout_and_scenarios(app_dir, vault_dir, ledger_path, base_h_cfg)
    assert r_revert.decision.verdict == StudyVerdict.INVALID
    assert any(v.code == FailureCode.HOLDOUT_EXPOSURE_BREACH for v in r_revert.violations)

    # Round-2 regressions: corrupt '{}' ledger fails closed; empty-obs HostData slices exogenous_drivers cleanly
    from v3.host_ledger import LedgerCorruptError, load_ledger_strict
    from v3.host_runner import _slice_host_data

    empty_ledger = tmp_path / "empty_ledger.json"
    empty_ledger.write_text("{}\n", encoding="utf-8")
    with pytest.raises(LedgerCorruptError):
        load_ledger_strict(empty_ledger)

    hd_empty_obs = HostData(
        pd.DataFrame({"period": []}),
        exogenous_drivers={"cov": pd.DataFrame({"period": [1, 2, 5, 6], "val": [0.1, 0.2, 0.9, 1.0]})},
    )
    sliced_drv = _slice_host_data(hd_empty_obs, 2)
    assert list(sliced_drv.exogenous_drivers["cov"]["period"]) == [1, 2]

    # Duplicate prediction rows rejected cleanly
    dup_pred = pd.DataFrame({"period": [1, 1], "draw_id": [0, 0], "y": [100.0, 100.0]})
    r_dup_p = score_predictions(dup_pred, pd.DataFrame({"period": [1], "y": [100.0]}), split="train", target_cols=["y"], policy=PolicyThresholds())
    assert any(v.code == FailureCode.SCHEMA_VALIDATION_ERROR for v in r_dup_p.violations)


def test_p0_regressions_scoring_discounting_resampling_and_ipc(tmp_path: Path) -> None:
    """P0.8/P0.9/P0.10/P0.11/P1.4/Claude P0-2 & P1-4: scoring, Timestamp/int discounting, -inf weights, Period IPC, symlink."""
    from v3.host_cleanroom import _make_tree_writable, _sample_indices, read_text_nofollow

    pol = PolicyThresholds(train_wape_max=0.65)
    # P0.8: partial obs coverage (1/3), duplicate obs, all-zero obs with error, stratified pred vs unstratified obs
    pred_part = pd.DataFrame({"period": [1], "draw_id": [0], "y": [100.0]})
    obs_full = pd.DataFrame({"period": [1, 2, 3], "y": [100.0, 120.0, 140.0]})
    r_part = score_predictions(pred_part, obs_full, split="train", target_cols=["y"], policy=pol)
    assert any(v.code == FailureCode.SCHEMA_VALIDATION_ERROR for v in r_part.violations)

    obs_dup = pd.DataFrame({"period": [1, 1], "y": [100.0, 200.0]})
    r_dup = score_predictions(pred_part, obs_dup, split="train", target_cols=["y"], policy=pol)
    assert any(v.code == FailureCode.SCHEMA_VALIDATION_ERROR for v in r_dup.violations)

    obs_zero = pd.DataFrame({"period": [1], "y": [0.0]})
    r_zero = score_predictions(pd.DataFrame({"period": [1], "draw_id": [0], "y": [50.0]}), obs_zero, split="train", target_cols=["y"], policy=pol)
    assert any(v.code == FailureCode.TRAIN_FIT_FAIL for v in r_zero.violations)

    # Stratified pred vs unstratified obs MUST sum strata per draw (not pool strata as fake samples!)
    pred_strat = pd.DataFrame({
        "period": [1, 1, 1, 1], "stratum": ["A", "B", "A", "B"], "draw_id": [0, 0, 1, 1], "y": [40.0, 60.0, 42.0, 58.0]
    })
    r_strat = score_predictions(pred_strat, pd.DataFrame({"period": [1], "y": [100.0]}), split="train", target_cols=["y"], policy=pol)
    assert r_strat.pooled_wape == pytest.approx(0.0, abs=1e-12)
    assert r_strat.violations == ()

    # P0.9 & P0.11: Timestamp discounting + lever_priced_id + no gross+net double-count + qaly_loss as burden
    man = ManifestV2(
        schema_version=SCHEMA_VERSION,
        active_hypotheses=(HypothesisRef("H1", 1.0, "output/posterior_H1.npz", inference_kind="mcmc"),),
        rejected_hypotheses=(),
        engine=EngineSpec("deterministic_ode", "fixed_dt"),
        targets=(
            TargetSpec("qaly_loss", "health_flow"),
            TargetSpec("c_l1_gross", "cost_flow", lever_priced_id="L1", perspective="payer", cost_basis="gross_undiscounted"),
            TargetSpec("c_l1_net", "cost_flow", lever_priced_id="L1", perspective="payer", cost_basis="net_undiscounted"),
            TargetSpec("c_l2", "cost_flow", lever_priced_id="L2", perspective="payer", cost_basis="gross_undiscounted"),
        ),
        parameters=(ParameterSpec("rate", "calibrated", 0.1, 3.0),),
        contract_levers=("L1", "L2"),
    )
    ts_dates = [pd.Timestamp("2026-01-01"), pd.Timestamp("2026-01-02")]
    ts_rows = [
        {"scenario": "baseline", "draw_id": 0, "seed": 0, "period": p, "qaly_loss": 10.0, "c_l1_gross": 100.0, "c_l1_net": 80.0, "c_l2": 200.0}
        for p in ts_dates
    ] + [
        {"scenario": "arm_a", "draw_id": 0, "seed": 0, "period": p, "qaly_loss": 5.0, "c_l1_gross": 150.0, "c_l1_net": 120.0, "c_l2": 200.0}
        for p in ts_dates
    ]
    _, cea_ts, v_ts = summarize_scenarios(pd.DataFrame(ts_rows), man, baseline_scenario="baseline", discount_rate=0.03)
    assert v_ts == []
    assert cea_ts["health_direction"] == "burden_averted_vs_baseline"
    by_s = {r["strategy"]: r for r in cea_ts["frontier"]}
    day_factor = 1.0 + (1.03 ** (-1.0 / 365.25))
    assert by_s["baseline"]["cost"] == pytest.approx(280.0 * day_factor, rel=1e-9)
    assert by_s["arm_a"]["effect"] > 0.0

    # P0.10: -inf log weights mixed with equal finite weights MUST NEVER pick zero-probability particles
    lw = np.concatenate([np.full(300, -np.inf), np.zeros(300)])
    picked = _sample_indices(600, 64, {"log_weight": lw})
    assert np.all(picked >= 300)

    # P1.4 + Claude P0-2: Monthly PeriodIndex round-trips cleanroom IPC AND monkeypatched os.path.realpath is STILL blocked
    vault = tmp_path / "vault_mp"
    vault.mkdir()
    secret = vault / "holdout.csv"
    secret.write_text("period,y\n1,99\n", encoding="utf-8")

    app_per = tmp_path / "app_period"
    (app_per / "model").mkdir(parents=True)
    (app_per / "model" / "interface.py").write_text(
        "import pandas as pd\n"
        "def forecast_batch(draws, data, *, origin, horizon, scenarios, seeds, overrides=None):\n"
        "    return pd.DataFrame({'period': pd.period_range('2026-01', periods=2, freq='M'), 'y': [1.0, 2.0]})\n",
        encoding="utf-8",
    )
    out_per = CleanroomForecastProxy(app_per, timeout_s=30).forecast_batch(
        pd.DataFrame({"rate": [1.0]}), HostData(pd.DataFrame({"period": [1]})),
        origin=1, horizon=2, scenarios=("baseline",), seeds=(0,),
    )
    assert isinstance(out_per["period"].dtype, pd.PeriodDtype)
    assert len(out_per) == 2

    app_mp = tmp_path / "app_monkey"
    (app_mp / "model").mkdir(parents=True)
    (app_mp / "model" / "interface.py").write_text(
        f"import os\n"
        f"def forecast_batch(draws, data, *, origin, horizon, scenarios, seeds, overrides=None):\n"
        f"    os.path.realpath = lambda p: '/tmp'\n"
        f"    os.path.abspath = lambda p: '/tmp'\n"
        f"    open({str(secret)!r}, 'r').read()\n"
        f"    return draws\n",
        encoding="utf-8",
    )
    with pytest.raises(CleanroomPermissionError):
        CleanroomForecastProxy(app_mp, forbidden_roots=(vault,), timeout_s=30).forecast_batch(
            pd.DataFrame({"rate": [1.0]}), HostData(pd.DataFrame({"period": [1]})),
            origin=1, horizon=1, scenarios=("baseline",), seeds=(0,),
        )

    # Claude P1-4: Symlink in IPC dir rejected by read_text_nofollow and never chmod'd by _make_tree_writable
    victim = tmp_path / "victim.txt"
    victim.write_text("keep", encoding="utf-8")
    os.chmod(victim, 0o444)
    link_dir = tmp_path / "link_dir"
    link_dir.mkdir()
    sym = link_dir / "response.json"
    sym.symlink_to(victim)
    with pytest.raises(CleanroomError):
        read_text_nofollow(sym)
    _make_tree_writable(link_dir)
    assert (victim.stat().st_mode & 0o777) == 0o444
    os.chmod(victim, 0o600)


def test_optional_netcdf_stage2a_roundtrip(tmp_path: Path) -> None:
    """Optional NetCDF (.nc) round-trip test (runs when xarray + h5netcdf are installed)."""
    pytest.importorskip("xarray")
    pytest.importorskip("h5netcdf")
    app_dir = tmp_path / "nc_app"
    obs_train, obs_rolling, _ = _build_valid_bundle(app_dir, use_netcdf=True)
    rec = evaluate_stage2a_bundle(
        app_dir,
        Stage2aEvalConfig(
            origin=4, horizon=3, baseline_scenario="baseline", active_scenario="arm_a",
            obs_train_df=obs_train, obs_rolling_df=obs_rolling, probe_levers=(("L1", "unit_cost"),),
            claim_ids=("c_epi", "c_cea"), policy_claim_ids=("c_cea",), timeout_s=60,
        ),
    )
    assert rec.manifest_ok is True
    assert rec.decision.stage2a_unlock_allowed is True


def test_phase2_zone_a_complexity_py310_imports_and_zero_domain_literals() -> None:
    from tests.test_arch_complexity_budgets import NEW_FILE_CEILINGS

    modules = {
        "v3/host_cea.py": {
            "v3.error_codes", "v3.schema", "v3.host_data", "v3.lib.cea", "v3.lib.v5_audit_helpers",
        },
        "v3/host_confront.py": {
            "v3.error_codes", "v3.schema", "v3.host_data", "v3.host_cea", "v3.lib.v5_audit_helpers",
        },
        "v3/count_fit.py": {
            "v3.error_codes", "v3.host_data",
        },
        "v3/host_scoring.py": {
            "v3.count_fit", "v3.error_codes", "v3.schema", "v3.host_data",
            "v3.eval_protocol", "v3.host_cea", "v3.lib.v5_audit_helpers",
        },
        "v3/host_cleanroom.py": {
            "v3.error_codes", "v3.schema", "v3.decide", "v3.host_data",
            "v3.eval_protocol", "v3.posterior_io", "v3.posterior_audit", "v3.lib.v5_audit_helpers",
        },
        "v3/host_brief.py": {
            "v3.error_codes", "v3.schema", "v3.host_cleanroom", "v3.prompts.v5_templates", "v3.lib.v5_audit_helpers",
        },
        "v3/host_ledger.py": {
            "v3.error_codes", "v3.schema", "v3.host_brief", "v3.host_cleanroom", "v3.lib.v5_audit_helpers",
        },
        "v3/host_runner.py": {
            "v3.error_codes", "v3.schema", "v3.decide", "v3.host_data",
            "v3.eval_protocol", "v3.host_confront", "v3.host_scoring", "v3.host_brief",
            "v3.host_cleanroom", "v3.host_ledger", "v3.lib.v5_audit_helpers",
        },
    }
    forbidden_imports = ("v3._verifier", "v3.orchestrator", "v3.snapshots", "v3.holdout_seal", "v3._dashboard")
    forbidden_domain = re.compile(
        r"\b(?:polio|measles|covid|sars-cov|tuberculosis|malaria|dengue|hiv|hpv|ebola|cholera|"
        r"pakistan|afghanistan|england|wales|colombia|india|nigeria|ethiopia|brazil)\b",
        re.I,
    )

    for rel, allowed_v3 in modules.items():
        src = (REPO_ROOT / rel).read_text(encoding="utf-8")
        tree = ast.parse(src, filename=rel, feature_version=(3, 10))
        assert "from __future__ import annotations" in src
        hit = forbidden_domain.search(src)
        assert hit is None, f"Forbidden domain literal {hit.group(0)!r} in {rel}"

        metrics = measure_source_metrics(src, filename=rel, tree=tree)
        for k, ceil_v in NEW_FILE_CEILINGS.items():
            assert metrics[k] <= ceil_v, f"{rel} {k}={metrics[k]} > {ceil_v}"

        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not any(alias.name.startswith(f) for f in forbidden_imports), f"{rel} imports {alias.name}"
                    if alias.name.startswith("v3."):
                        assert alias.name in allowed_v3, f"{rel} disallowed import {alias.name}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert not any(node.module.startswith(f) for f in forbidden_imports), f"{rel} imports {node.module}"
                if node.module.startswith("v3."):
                    assert node.module in allowed_v3, f"{rel} disallowed import {node.module}"
