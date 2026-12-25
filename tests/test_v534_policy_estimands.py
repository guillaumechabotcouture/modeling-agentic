"""Unit and regression tests for v5.3.4 Milestone 1: typed policy estimands & contrast contracts.

Covers:
  1. `TargetSpec.aggregation` (`sum|mean|last`) and `EstimandSpec` strict schema validation & round-trip.
  2. Non-additive `observable` horizon/stratum collapse (stays in per-period range, never sums across periods)
     vs additive `health_flow`, `cost_flow`, and `observable(aggregation='sum')` collapse.
  3. Default draw-paired contrasts in `summarize_scenarios`: baseline self-contrast == 0.0, correlated draw
     quantiles computed on paired `base - interv` and `100 * (base - interv) / base` before summarization,
     zero-denominator suppression, `resolve_health_direction` integration, and row-order invariance.
  4. Explicit `ManifestV2.estimands`: milestone snapshots, stratum slices, `level` / `difference` /
     `relative_reduction`, direction overrides, and honest `not_produced` records (never fabricated).
  5. `render_host_numbers` (`R:est:<id>:*` tokens), `build_dmb_scalar_outputs` diagnostic filtering,
     `_fmt_report_decimal` / `augment_report_with_traceability` comma-grouped fixed-point formatting,
     and `Host-Verified Policy Estimands` (`WITHHELD` zero-leak and `NOT_PRODUCED` reasons).

100% synthetic, domain-free, deterministic, Python 3.10+ compatible, and `python -O` safe.
"""
from __future__ import annotations

import json
import math
import os
import re
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Sequence

import numpy as np
import pandas as pd
import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from v3.error_codes import ClaimTier, StudyVerdict
from v3.host_brief import render_host_numbers, render_publication_brief
from v3.host_cea import summarize_scenarios, target_reducer
from v3.lib.dmb_format import (
    _fmt_report_decimal,
    assemble_dmb_export_bundle,
    augment_report_with_traceability,
    build_dmb_scalar_outputs,
    normalize_scenarios_csv_text,
)
from v3.lib.v5_audit_helpers import resolve_health_direction
from v3.schema import (
    SCHEMA_VERSION,
    EngineSpec,
    EstimandSpec,
    HypothesisRef,
    ManifestV2,
    SchemaError,
    TargetSpec,
)


def _make_manifest(
    targets: Sequence[TargetSpec],
    estimands: Sequence[EstimandSpec] = (),
) -> ManifestV2:
    return ManifestV2(
        schema_version=SCHEMA_VERSION,
        active_hypotheses=(HypothesisRef("H1", 1.0, "output/post.npz", inference_kind="mcmc"),),
        rejected_hypotheses=(),
        engine=EngineSpec("deterministic_ode", "fixed_dt", probe_replicates=1),
        targets=tuple(targets),
        estimands=tuple(estimands),
    )


def _row_lookup(df: pd.DataFrame, scenario: str, target_id: str) -> dict[str, Any]:
    sub = df.loc[(df["scenario"] == scenario) & (df["target_id"] == target_id)]
    assert len(sub) == 1, f"Expected 1 row for ({scenario!r}, {target_id!r}), found {len(sub)}"
    return dict(sub.iloc[0].to_dict())


def test_v534_target_aggregation_and_estimand_schema_validation() -> None:
    # TargetSpec.aggregation accepts sum|mean|last|None and omits None on serialization.
    for agg in ("sum", "mean", "last"):
        t = TargetSpec("metric_a", "observable", aggregation=agg)
        d = t.to_dict()
        assert d["aggregation"] == agg
        assert TargetSpec.from_dict(d) == t
    t_default = TargetSpec("metric_default", "observable")
    assert "aggregation" not in t_default.to_dict()
    assert TargetSpec.from_dict(t_default.to_dict()) == t_default

    for bad_agg in ("median", "min", "", 123, True):
        with pytest.raises(SchemaError):
            TargetSpec("metric_bad", "observable", aggregation=bad_agg)  # type: ignore[arg-type]

    # EstimandSpec rejects comparator when contrast='level', unknown keys, bad choices, bool/nonfinite bounds.
    with pytest.raises(SchemaError, match="comparator forbidden"):
        EstimandSpec("e_bad_comp", "deaths", "strategy_a", reducer="sum", contrast="level", comparator="baseline")

    with pytest.raises(SchemaError, match="unknown keys"):
        EstimandSpec.from_dict({"estimand_id": "e1", "target_id": "deaths", "scenario": "s1", "extra": 1})

    assert EstimandSpec("e_last_red", "deaths", "s1", reducer="last").reducer == "last"
    with pytest.raises(SchemaError):
        EstimandSpec("e_bad_red", "deaths", "s1", reducer="median")  # type: ignore[arg-type]
    with pytest.raises(SchemaError):
        EstimandSpec("e_bad_con", "deaths", "s1", contrast="ratio")  # type: ignore[arg-type]
    with pytest.raises(SchemaError):
        EstimandSpec("e_bad_dir", "deaths", "s1", direction="neutral")  # type: ignore[arg-type]

    for bad_bound in (True, False, float("nan"), float("inf"), float("-inf"), "", "   ", "oops", "2025-13", [1]):
        with pytest.raises(SchemaError):
            EstimandSpec("e_bad_start", "deaths", "s1", period_start=bad_bound)  # type: ignore[arg-type]
        with pytest.raises(SchemaError):
            EstimandSpec("e_bad_end", "deaths", "s1", period_end=bad_bound)  # type: ignore[arg-type]

    # Inverted period bounds fail fast in schema construction.
    with pytest.raises(SchemaError, match="period_start"):
        EstimandSpec("e_inv_num", "deaths", "s1", period_start=10, period_end=5.0)
    with pytest.raises(SchemaError, match="period_start"):
        EstimandSpec("e_inv_iso", "deaths", "s1", period_start="2026-01", period_end="2025-12")

    # Valid period bounds (int, finite float, ISO str, None) round-trip via to_dict / from_dict.
    for p_lo, p_hi in ((1, 5), (0.5, 2.5), ("2025-01", "2025-12"), (None, 10)):
        est = EstimandSpec(
            estimand_id="e_ok",
            target_id="deaths",
            scenario="strategy_a",
            reducer="sum",
            contrast="difference",
            comparator="baseline",
            stratum="north",
            period_start=p_lo,
            period_end=p_hi,
            unit="events_averted",
            direction="burden",
        )
        assert EstimandSpec.from_dict(est.to_dict()) == est

    # ManifestV2 estimand cross-checks: unknown target_id, duplicate estimand_id, non-additive sum forbidden.
    base_targets = (
        TargetSpec("deaths", "health_flow"),
        TargetSpec("total_cost", "cost_flow", perspective="payer"),
        TargetSpec("units_tx", "resource_flow", lever_id="lever_a", flow_role="treated"),
        TargetSpec("obs_rate", "observable"),
        TargetSpec("obs_mean", "observable", aggregation="mean"),
        TargetSpec("obs_last", "observable", aggregation="last"),
        TargetSpec("obs_sum", "observable", aggregation="sum"),
        TargetSpec("peak_evt", "event_metric"),
        TargetSpec("min_comp", "conservation", conservation_role="min_state"),
        TargetSpec("min_comp_agg", "conservation", conservation_role="min_state", aggregation="sum"),
        TargetSpec("flow_mean", "health_flow", aggregation="mean"),
        TargetSpec("flow_last", "health_flow", aggregation="last"),
    )

    with pytest.raises(SchemaError, match="unknown target_id"):
        _make_manifest(base_targets, (EstimandSpec("e_unk", "missing_target", "s1"),))

    with pytest.raises(SchemaError, match="duplicate identifier"):
        _make_manifest(
            base_targets,
            (EstimandSpec("dup_e", "deaths", "s1"), EstimandSpec("dup_e", "deaths", "s2")),
        )

    non_additive_ids = ("obs_rate", "obs_mean", "obs_last", "peak_evt", "min_comp", "min_comp_agg", "flow_mean", "flow_last")
    for tid in non_additive_ids:
        with pytest.raises(SchemaError, match="non-additive"):
            _make_manifest(base_targets, (EstimandSpec(f"sum_{tid}", tid, "s1", reducer="sum"),))

    # Additive targets allow reducer='sum'; non-additive targets allow reducer='snapshot'|'mean'.
    valid_ests = (
        EstimandSpec("e_deaths_sum", "deaths", "s1", reducer="sum", contrast="difference", comparator="baseline"),
        EstimandSpec("e_cost_sum", "total_cost", "s1", reducer="sum", contrast="level"),
        EstimandSpec("e_res_sum", "units_tx", "s1", reducer="sum", contrast="level"),
        EstimandSpec("e_obs_sum", "obs_sum", "s1", reducer="sum", contrast="level"),
        EstimandSpec("e_obs_snap", "obs_rate", "s1", reducer="snapshot", contrast="level", period_start=3, period_end=3),
        EstimandSpec("e_evt_mean", "peak_evt", "s1", reducer="mean", contrast="level"),
        EstimandSpec("e_min_snap", "min_comp", "s1", reducer="snapshot", contrast="level"),
    )
    man = _make_manifest(base_targets, valid_ests)
    dumped = man.to_dict()
    assert len(dumped["estimands"]) == len(valid_ests)
    assert ManifestV2.from_dict(dumped) == man

    # Manifest with no estimands omits 'estimands' from to_dict() and round-trips cleanly.
    man_empty = _make_manifest(base_targets)
    dumped_empty = man_empty.to_dict()
    assert "estimands" not in dumped_empty
    assert ManifestV2.from_dict(dumped_empty) == man_empty


def test_v534_non_additive_observable_collapse_and_additive_flows() -> None:
    targets = (
        TargetSpec("coverage_pct", "observable"),
        TargetSpec("stock_index", "observable", aggregation="last"),
        TargetSpec("rate_avg", "observable", aggregation="mean"),
        TargetSpec("incident_obs", "observable", aggregation="sum"),
        TargetSpec("burden_deaths", "health_flow", health_direction="burden"),
        TargetSpec("total_cost", "cost_flow", perspective="payer"),
        TargetSpec("peak_rate", "event_metric"),
        TargetSpec("min_state", "conservation", conservation_role="min_state"),
    )
    expected_reducers = {
        "coverage_pct": "last",
        "stock_index": "last",
        "rate_avg": "mean",
        "incident_obs": "sum",
        "burden_deaths": "sum",
        "total_cost": "sum",
        "peak_rate": "mean",
        "min_state": "min",
    }
    for t in targets:
        assert target_reducer(t) == expected_reducers[t.target_id]
    assert target_reducer(TargetSpec("ms_override", "conservation", conservation_role="min_state", aggregation="sum")) == "min"

    rows: list[dict[str, Any]] = []
    for sc in ("baseline", "strategy_a"):
        scale = 1.0 if sc == "baseline" else 0.75
        for draw_id in range(6):
            for period in range(1, 11):
                for st_idx, stratum in enumerate(("stratum_a", "stratum_b")):
                    rows.append({
                        "scenario": sc,
                        "draw_id": draw_id,
                        "period": period,
                        "stratum": stratum,
                        "coverage_pct": 80.0,
                        "stock_index": float(10 * period + 20 * st_idx),
                        "rate_avg": float(period + 4 * st_idx),
                        "incident_obs": 5.0 * scale,
                        "burden_deaths": 10.0 * scale,
                        "total_cost": 100.0 * (1.0 if sc == "baseline" else 1.5),
                        "peak_rate": float(2 * period + 6 * st_idx),
                        "min_state": float(100 - 3 * period - 5 * st_idx),
                    })
    df = pd.DataFrame(rows)
    # Shuffle rows so period ordering must be resolved via period key, never DataFrame order.
    shuffled_df = df.iloc[np.random.default_rng(42).permutation(len(df))].reset_index(drop=True)
    man = _make_manifest(targets)

    summary_df, cea, viols = summarize_scenarios(
        shuffled_df, man, baseline_scenario="baseline", discount_rate=0.0, expected_scenarios=("baseline", "strategy_a"),
    )
    assert viols == []
    assert cea["available"] is True

    # Non-additive coverage_pct MUST remain 80.0 (never 800.0 across 10 periods or 1600.0 across 2 strata!).
    cov_row = _row_lookup(summary_df, "baseline", "coverage_pct")
    assert cov_row["point"] == pytest.approx(80.0, abs=1e-12)
    assert cov_row["ci_low"] == pytest.approx(80.0, abs=1e-12)
    assert cov_row["ci_high"] == pytest.approx(80.0, abs=1e-12)

    # stock_index (last): period-10 mean across strata (100 and 120) == 110.0.
    assert _row_lookup(summary_df, "baseline", "stock_index")["point"] == pytest.approx(110.0, abs=1e-12)
    # rate_avg (mean): per-period stratum mean is period + 2; mean over 1..10 is 5.5 + 2 = 7.5.
    assert _row_lookup(summary_df, "baseline", "rate_avg")["point"] == pytest.approx(7.5, abs=1e-12)
    # peak_rate (event_metric -> mean): per-period stratum mean is 2*period + 3; mean over 1..10 is 14.0.
    assert _row_lookup(summary_df, "baseline", "peak_rate")["point"] == pytest.approx(14.0, abs=1e-12)
    # min_state (conservation/min_state -> min): min at period=10, st_idx=1 -> 100 - 30 - 5 = 65.0.
    assert _row_lookup(summary_df, "baseline", "min_state")["point"] == pytest.approx(65.0, abs=1e-12)

    # Additive observable(aggregation='sum'), health_flow, and cost_flow sum across 2 strata x 10 periods.
    assert _row_lookup(summary_df, "baseline", "incident_obs")["point"] == pytest.approx(5.0 * 2 * 10, abs=1e-12)
    assert _row_lookup(summary_df, "strategy_a", "incident_obs")["point"] == pytest.approx(5.0 * 0.75 * 2 * 10, abs=1e-12)
    assert _row_lookup(summary_df, "baseline", "burden_deaths")["point"] == pytest.approx(10.0 * 2 * 10, abs=1e-12)
    assert _row_lookup(summary_df, "strategy_a", "burden_deaths")["point"] == pytest.approx(10.0 * 0.75 * 2 * 10, abs=1e-12)
    assert _row_lookup(summary_df, "baseline", "total_cost")["point"] == pytest.approx(100.0 * 2 * 10, abs=1e-12)
    assert _row_lookup(summary_df, "strategy_a", "total_cost")["point"] == pytest.approx(150.0 * 2 * 10, abs=1e-12)


def test_v534_default_draw_paired_contrasts_and_row_order_invariance() -> None:
    # Verify resolve_health_direction behavior used by default contrasts.
    t_deaths = TargetSpec("deaths", "health_flow")
    t_qalys = TargetSpec("qalys_gained", "health_flow")
    t_score = TargetSpec("health_score", "observable", health_direction="benefit", aggregation="last")
    t_raw = TargetSpec("raw_coverage", "observable")
    t_zero = TargetSpec("zero_burden", "health_flow", health_direction="burden")
    t_cost = TargetSpec("total_cost", "cost_flow", perspective="payer")
    assert resolve_health_direction(t_deaths) is False
    assert resolve_health_direction(t_qalys) is True
    assert resolve_health_direction(t_score) is True
    assert resolve_health_direction(t_raw) is None

    # Construct 30 correlated draws where paired median(base - interv) (~5) differs sharply
    # from naive marginal median(base) - median(interv) (~25)!
    rows: list[dict[str, Any]] = []
    for draw_id in range(30):
        jitter = 0.05 * (draw_id % 10)
        if draw_id < 10:
            b_d, s_d = 100.0 + jitter, 95.0 + jitter
            b_q, s_q = 40.0 + jitter, 42.0 + jitter
        elif draw_id < 20:
            b_d, s_d = 120.0 + jitter, 20.0 + jitter
            b_q, s_q = 50.0 + jitter, 100.0 + jitter
        else:
            b_d, s_d = 500.0 + jitter, 495.0 + jitter
            b_q, s_q = 200.0 + jitter, 202.0 + jitter

        for seed in (0, 1):
            sd_off = 0.01 * seed
            for period in (1, 2):
                # Split flows equally across 2 periods; stocks stay at per-period level.
                b_zero = 0.0 if (draw_id == 0 and seed == 0) else 10.0
                for sc, d_val, q_val, sc_val, z_val, c_val in (
                    ("baseline", b_d + sd_off, b_q + sd_off, 60.0 + 0.2 * draw_id, b_zero, 1000.0),
                    ("strategy_a", s_d + sd_off, s_q + sd_off, 72.0 + 0.2 * draw_id, max(0.0, b_zero - 2.0), 1200.0),
                ):
                    rows.append({
                        "scenario": sc,
                        "draw_id": draw_id,
                        "seed": seed,
                        "period": period,
                        "deaths": 0.5 * d_val,
                        "qalys_gained": 0.5 * q_val,
                        "health_score": sc_val,
                        "raw_coverage": 85.0,
                        "zero_burden": 0.5 * z_val,
                        "total_cost": 0.5 * c_val,
                    })

    scen_df = pd.DataFrame(rows)
    man = _make_manifest((t_deaths, t_qalys, t_score, t_raw, t_zero, t_cost))

    summary_df, cea, viols = summarize_scenarios(
        scen_df, man, baseline_scenario="baseline", discount_rate=0.03, expected_scenarios=("baseline", "strategy_a"),
    )
    assert viols == []
    assert cea["available"] is True

    # 1. Baseline self-contrasts MUST be identically 0.0 across point/ci_low/ci_high.
    for tid in (
        "deaths_averted_net", "deaths_pct_reduction_net",
        "incremental_qalys_gained", "qalys_gained_pct_change",
        "incremental_health_score", "health_score_pct_change",
        "zero_burden_averted_net",
    ):
        r = _row_lookup(summary_df, "baseline", tid)
        assert r["point"] == 0.0 and r["ci_low"] == 0.0 and r["ci_high"] == 0.0

    # 2. Observable without health_direction emits NO default contrasts; zero baseline draw suppresses pct_reduction.
    present_tids = set(summary_df["target_id"].tolist())
    assert "raw_coverage_averted_net" not in present_tids and "incremental_raw_coverage" not in present_tids
    assert "zero_burden_averted_net" in present_tids and "zero_burden_pct_reduction_net" not in present_tids

    # 3. Independent pandas draw-paired reference check BEFORE quantile summarization.
    collapsed = scen_df.groupby(["scenario", "draw_id", "seed"], as_index=False).agg({
        "deaths": "sum",
        "qalys_gained": "sum",
        "health_score": "last",
    })
    b_col = collapsed.loc[collapsed["scenario"] == "baseline"].set_index(["draw_id", "seed"])
    s_col = collapsed.loc[collapsed["scenario"] == "strategy_a"].set_index(["draw_id", "seed"])
    paired = s_col.join(b_col, lsuffix="_s", rsuffix="_b", how="inner")

    d_averted = (paired["deaths_b"] - paired["deaths_s"]).to_numpy(dtype=float)
    d_pct_red = 100.0 * d_averted / paired["deaths_b"].to_numpy(dtype=float)
    q_inc = (paired["qalys_gained_s"] - paired["qalys_gained_b"]).to_numpy(dtype=float)
    q_pct = 100.0 * q_inc / paired["qalys_gained_b"].to_numpy(dtype=float)
    hs_inc = (paired["health_score_s"] - paired["health_score_b"]).to_numpy(dtype=float)

    for tid, arr in (
        ("deaths_averted_net", d_averted),
        ("deaths_pct_reduction_net", d_pct_red),
        ("incremental_qalys_gained", q_inc),
        ("qalys_gained_pct_change", q_pct),
        ("incremental_health_score", hs_inc),
    ):
        rec = _row_lookup(summary_df, "strategy_a", tid)
        assert rec["point"] == pytest.approx(float(np.median(arr)), abs=1e-12)
        assert rec["ci_low"] == pytest.approx(float(np.quantile(arr, 0.025)), abs=1e-12)
        assert rec["ci_high"] == pytest.approx(float(np.quantile(arr, 0.975)), abs=1e-12)

    # Confirm correlated-draw separation: paired median (~5) vs naive marginal difference (~25).
    naive_diff = float(np.median(paired["deaths_b"]) - np.median(paired["deaths_s"]))
    naive_pct = 100.0 * naive_diff / float(np.median(paired["deaths_b"]))
    paired_diff_pt = _row_lookup(summary_df, "strategy_a", "deaths_averted_net")["point"]
    paired_pct_pt = _row_lookup(summary_df, "strategy_a", "deaths_pct_reduction_net")["point"]
    assert abs(paired_diff_pt - naive_diff) > 15.0
    assert abs(paired_pct_pt - naive_pct) > 10.0

    # 4. Row-order invariance under deterministic full-table shuffle.
    perm = np.random.default_rng(777).permutation(len(scen_df))
    shuf_summary, shuf_cea, shuf_viols = summarize_scenarios(
        scen_df.iloc[perm].reset_index(drop=True),
        man,
        baseline_scenario="baseline",
        discount_rate=0.03,
        expected_scenarios=("baseline", "strategy_a"),
    )
    assert shuf_viols == []
    assert shuf_cea == cea
    a_sorted = summary_df.sort_values(["scenario", "target_id"]).reset_index(drop=True)
    b_sorted = shuf_summary.sort_values(["scenario", "target_id"]).reset_index(drop=True)
    assert list(a_sorted["scenario"]) == list(b_sorted["scenario"])
    assert list(a_sorted["target_id"]) == list(b_sorted["target_id"])
    assert list(a_sorted["units_or_kind"]) == list(b_sorted["units_or_kind"])
    for col in ("point", "ci_low", "ci_high"):
        np.testing.assert_allclose(a_sorted[col].to_numpy(dtype=float), b_sorted[col].to_numpy(dtype=float), atol=1e-12)


def test_v534_explicit_estimands_milestones_strata_contrasts_and_not_produced() -> None:
    targets = (
        TargetSpec("deaths", "health_flow", health_direction="burden"),
        TargetSpec("coverage_pct", "observable"),
        TargetSpec("total_cost", "cost_flow", perspective="payer"),
        TargetSpec("zero_target", "health_flow", health_direction="burden"),
    )
    estimands = (
        EstimandSpec(
            "cov_p3_level", "coverage_pct", "strategy_a",
            reducer="snapshot", contrast="level", period_start=3, period_end=3, unit="pct",
        ),
        EstimandSpec(
            "cov_p9_level", "coverage_pct", "strategy_a",
            reducer="snapshot", contrast="level", period_start=9, period_end=9, unit="pct",
        ),
        EstimandSpec(
            "cov_north_p9", "coverage_pct", "strategy_a",
            reducer="snapshot", contrast="level", stratum="north", period_end=9, unit="pct",
        ),
        EstimandSpec(
            "deaths_diff_north_p1_p5", "deaths", "strategy_a",
            reducer="sum", contrast="difference", stratum="north", period_start=1, period_end=5, unit="deaths_averted",
        ),
        EstimandSpec(
            "deaths_relred_b_vs_a", "deaths", "strategy_b",
            reducer="sum", contrast="relative_reduction", comparator="strategy_a", period_start=1, period_end=10, unit="pct",
        ),
        EstimandSpec(
            "cov_gain_benefit", "coverage_pct", "strategy_a",
            reducer="mean", contrast="difference", direction="benefit", period_start=1, period_end=5, unit="pct_pts",
        ),
        EstimandSpec(
            "bad_zero_denom", "zero_target", "strategy_a",
            reducer="sum", contrast="relative_reduction", period_start=5, period_end=5,
        ),
        EstimandSpec("bad_missing_stratum", "deaths", "strategy_a", reducer="sum", contrast="level", stratum="ghost_stratum"),
        EstimandSpec("bad_empty_window", "deaths", "strategy_a", reducer="sum", contrast="level", period_start=50, period_end=60),
        EstimandSpec("bad_missing_scenario", "deaths", "ghost_scenario", reducer="sum", contrast="level"),
        EstimandSpec("bad_missing_comp", "deaths", "strategy_a", reducer="sum", contrast="difference", comparator="ghost_comp"),
        EstimandSpec("bad_period_kind", "deaths", "strategy_a", reducer="sum", contrast="level", period_start="2025-01"),
    )
    man = _make_manifest(targets, estimands)

    rows: list[dict[str, Any]] = []
    for draw_id in range(16):
        d_scale = 1.0 + 0.04 * draw_id
        for period in range(1, 11):
            for stratum, st_mult, cov_off in (("north", 1.2, 6.0), ("south", 0.8, -6.0)):
                for sc, death_m, cov_base, cost_v in (
                    ("baseline", 1.0, 50.0, 100.0),
                    ("strategy_a", 0.7, 55.0 + 3.0 * period, 140.0),
                    ("strategy_b", 0.5, 60.0 + 3.5 * period, 190.0),
                ):
                    z_val = 0.0 if (sc == "baseline" and period == 5 and draw_id == 0) else 10.0 * d_scale
                    rows.append({
                        "scenario": sc,
                        "draw_id": draw_id,
                        "period": period,
                        "stratum": stratum,
                        "deaths": 20.0 * d_scale * st_mult * death_m,
                        "coverage_pct": cov_base + cov_off + 0.25 * draw_id,
                        "total_cost": cost_v * st_mult,
                        "zero_target": z_val,
                    })
    scen_df = pd.DataFrame(rows)
    summary_df, cea, viols = summarize_scenarios(
        scen_df, man, baseline_scenario="baseline", discount_rate=0.03,
        expected_scenarios=("baseline", "strategy_a", "strategy_b"),
    )
    assert viols == []
    est_by_id = {r["estimand_id"]: r for r in cea["estimands"]}
    assert len(est_by_id) == len(estimands)

    # Milestone snapshots at period 3 vs period 9 and stratum slice north at period 9.
    p3_draws = np.array([55.0 + 3.0 * 3 + 0.25 * d for d in range(16)], dtype=float)
    p9_draws = np.array([55.0 + 3.0 * 9 + 0.25 * d for d in range(16)], dtype=float)
    p9_north_draws = p9_draws + 6.0
    for eid, arr in (("cov_p3_level", p3_draws), ("cov_p9_level", p9_draws), ("cov_north_p9", p9_north_draws)):
        rec = est_by_id[eid]
        assert rec["status"] == "produced" and rec["reason"] is None and rec["comparator"] is None
        assert rec["point"] == pytest.approx(float(np.median(arr)), abs=1e-12)
        assert rec["ci_low"] == pytest.approx(float(np.quantile(arr, 0.025)), abs=1e-12)
        assert rec["ci_high"] == pytest.approx(float(np.quantile(arr, 0.975)), abs=1e-12)
        s_row = _row_lookup(summary_df, "strategy_a", eid)
        assert s_row["point"] == pytest.approx(rec["point"], abs=1e-12)
    assert est_by_id["cov_p9_level"]["point"] > est_by_id["cov_p3_level"]["point"] + 15.0
    assert est_by_id["cov_north_p9"]["point"] == pytest.approx(est_by_id["cov_p9_level"]["point"] + 6.0, abs=1e-12)

    # Stratum-sliced difference (burden: baseline - strategy_a on north periods 1..5).
    north_p1_p5 = np.array([5 * 20.0 * (1.0 + 0.04 * d) * 1.2 * (1.0 - 0.7) for d in range(16)], dtype=float)
    r_diff = est_by_id["deaths_diff_north_p1_p5"]
    assert r_diff["status"] == "produced" and r_diff["comparator"] == "baseline"
    assert r_diff["point"] == pytest.approx(float(np.median(north_p1_p5)), abs=1e-12)
    assert r_diff["ci_low"] == pytest.approx(float(np.quantile(north_p1_p5, 0.025)), abs=1e-12)
    assert r_diff["ci_high"] == pytest.approx(float(np.quantile(north_p1_p5, 0.975)), abs=1e-12)

    # Relative reduction with explicit comparator strategy_a vs strategy_b: 100 * (0.7 - 0.5) / 0.7.
    expected_rel = 100.0 * (0.7 - 0.5) / 0.7
    r_rel = est_by_id["deaths_relred_b_vs_a"]
    assert r_rel["status"] == "produced" and r_rel["comparator"] == "strategy_a"
    assert r_rel["point"] == pytest.approx(expected_rel, abs=1e-12)
    assert r_rel["ci_low"] == pytest.approx(expected_rel, abs=1e-12)
    assert r_rel["ci_high"] == pytest.approx(expected_rel, abs=1e-12)

    # Direction='benefit' override computes strategy_a - baseline > 0.
    r_ben = est_by_id["cov_gain_benefit"]
    assert r_ben["status"] == "produced"
    assert r_ben["point"] == pytest.approx((55.0 + 3.0 * 3.0) - 50.0, abs=1e-12)

    # Every not_produced failure mode MUST have exact reason, None quantiles, and NEVER appear in summary_df!
    expected_failures = {
        "bad_zero_denom": "zero_comparator_denominator",
        "bad_missing_stratum": "missing_stratum_rows",
        "bad_empty_window": "empty_period_window",
        "bad_missing_scenario": "missing_scenario_rows",
        "bad_missing_comp": "missing_comparator_rows",
        "bad_period_kind": "period_kind_mismatch",
    }
    summary_tids = set(summary_df["target_id"].tolist())
    for eid, want_reason in expected_failures.items():
        rec = est_by_id[eid]
        assert rec["status"] == "not_produced"
        assert rec["reason"] == want_reason
        assert rec["point"] is None and rec["ci_low"] is None and rec["ci_high"] is None
        assert eid not in summary_tids

    # Unstratified DataFrame + estimand requesting stratum -> missing_stratum_column.
    unstrat_df = scen_df.loc[scen_df["stratum"] == "north"].drop(columns=["stratum"]).reset_index(drop=True)
    man_unstrat = _make_manifest(
        (TargetSpec("deaths", "health_flow"), TargetSpec("total_cost", "cost_flow", perspective="payer")),
        (EstimandSpec("need_stratum", "deaths", "strategy_a", reducer="sum", contrast="level", stratum="north"),),
    )
    u_sum, u_cea, u_viols = summarize_scenarios(unstrat_df, man_unstrat, baseline_scenario="baseline")
    assert u_viols == []
    assert u_cea["estimands"][0]["status"] == "not_produced"
    assert u_cea["estimands"][0]["reason"] == "missing_stratum_column"
    assert "need_stratum" not in set(u_sum["target_id"].tolist())


def test_v534_host_numbers_dmb_scalars_and_report_traceability(tmp_path: Path) -> None:
    targets = (
        TargetSpec("deaths", "health_flow", health_direction="burden"),
        TargetSpec("total_cost", "cost_flow", perspective="payer"),
        TargetSpec("coverage_pct", "observable"),
        TargetSpec("peak_val", "event_metric"),
        TargetSpec("units_treated", "resource_flow", lever_id="lever_alpha", flow_role="treated"),
        TargetSpec("min_state", "conservation", conservation_role="min_state"),
        TargetSpec("total_mass", "conservation", conservation_role="total_mass"),
        TargetSpec("ledger_residual", "conservation", conservation_role="ledger_residual"),
        TargetSpec("zero_flow", "health_flow", health_direction="burden"),
    )
    estimands = (
        EstimandSpec(
            "averted_total_deaths", "deaths", "strategy_a",
            reducer="sum", contrast="difference", unit="deaths",
        ),
        EstimandSpec(
            "unavail_rel_red", "zero_flow", "strategy_a",
            reducer="sum", contrast="relative_reduction", unit="pct",
        ),
    )
    man = _make_manifest(targets, estimands)

    rows: list[dict[str, Any]] = []
    for draw_id in range(8):
        for period in (1, 2):
            for sc, d_val, c_val, cov_v, z_v in (
                ("baseline", 1_000_000.0 + 1000.0 * draw_id, 5_000_000.0, 60.0, 0.0),
                ("strategy_a", 382_716.5 + 1000.0 * draw_id, 6_500_000.0, 82.5, 0.0),
            ):
                rows.append({
                    "scenario": sc,
                    "draw_id": draw_id,
                    "period": period,
                    "deaths": d_val,
                    "total_cost": c_val,
                    "coverage_pct": cov_v,
                    "peak_val": 45.0,
                    "units_treated": 250.0,
                    "min_state": 12.0,
                    "total_mass": 100_000.0,
                    "ledger_residual": 0.0,
                    "zero_flow": z_v,
                })
    summary_df, cea, viols = summarize_scenarios(
        pd.DataFrame(rows), man, baseline_scenario="baseline", discount_rate=0.0,
        expected_scenarios=("baseline", "strategy_a"),
    )
    assert viols == [] and cea["available"] is True

    # 1. render_host_numbers emits R:est:<id>:{point,lo,hi,status} (and reason for not_produced).
    app_dir = tmp_path / "study_app"
    (app_dir / "output").mkdir(parents=True)
    receipt = SimpleNamespace(
        committed_digest="sha256:abc123",
        holdout_looks=1,
        decision=SimpleNamespace(
            verdict=StudyVerdict.SCOPED,
            stage2a_unlock_allowed=True,
            claim_tiers={"C1": ClaimTier.DIRECTIONAL},
        ),
        holdout_report={"pooled_wape": 0.08, "coverage_95": 0.92, "mean_crps": 12.5},
        scenarios_rows=summary_df.to_dict("records"),
        cea_summary=cea,
    )
    nums_path = render_host_numbers(app_dir, receipt)
    tokens = json.loads(nums_path.read_text(encoding="utf-8"))

    expected_averted = 2.0 * (1_000_000.0 - 382_716.5)  # 1,234,567.0
    assert tokens["R:est:averted_total_deaths:point"] == pytest.approx(expected_averted, abs=1e-9)
    assert tokens["R:est:averted_total_deaths:lo"] == pytest.approx(expected_averted, abs=1e-9)
    assert tokens["R:est:averted_total_deaths:hi"] == pytest.approx(expected_averted, abs=1e-9)
    assert tokens["R:est:averted_total_deaths:status"] == "produced"
    assert "R:est:averted_total_deaths:reason" not in tokens

    assert tokens["R:est:unavail_rel_red:status"] == "not_produced"
    assert tokens["R:est:unavail_rel_red:reason"] == "zero_comparator_denominator"
    for suf in ("point", "lo", "hi"):
        assert f"R:est:unavail_rel_red:{suf}" not in tokens

    brief_p = app_dir / "output" / "publication_brief.md"
    brief_p.write_text(
        "# Study Brief\nAverted: {{R:est:averted_total_deaths:point}} (status={{R:est:averted_total_deaths:status}}).\n"
        "Unavailable estimand status: {{R:est:unavail_rel_red:status}}.\n",
        encoding="utf-8",
    )
    render_res = render_publication_brief(brief_p, nums_path)
    assert render_res["render_ok"] is True and render_res["n_replaced"] == 3

    # 2. build_dmb_scalar_outputs filters conservation / resource_flow / min_state / ledger_residual diagnostics.
    _, scen_map, has_rows = normalize_scenarios_csv_text(summary_df.to_csv(index=False))
    assert has_rows is True
    # Also inject min_state & ledger_residual under a non-conservation kind to verify target-name filter too.
    scen_map["baseline"]["min_state"] = {"point": 12.0, "ci_low": 12.0, "ci_high": 12.0, "units_or_kind": "observable"}
    scen_map["baseline"]["ledger_residual"] = {"point": 0.0, "ci_low": 0.0, "ci_high": 0.0, "units_or_kind": "observable"}
    scalars = build_dmb_scalar_outputs(scen_map, cea)

    for forbidden_sub in ("min_state", "ledger_residual", "total_mass", "units_treated", "unavail_rel_red"):
        assert not any(forbidden_sub in k for k in scalars), f"Diagnostic/unavailable key leaked: {forbidden_sub}"

    for must_have in (
        "baseline_deaths",
        "strategy_a_deaths",
        "strategy_a_total_cost",
        "strategy_a_coverage_pct",
        "strategy_a_peak_val",
        "strategy_a_deaths_averted_net",
        "strategy_a_deaths_pct_reduction_net",
        "averted_total_deaths",
        "strategy_a_icer",
        "strategy_a_inc_cost",
        "strategy_a_inc_effect",
    ):
        assert must_have in scalars, f"Expected policy/contrast/estimand/CEA key missing: {must_have}"

    # 3. _fmt_report_decimal & augment_report_with_traceability: comma-grouped fixed-point, no e+/e-.
    assert _fmt_report_decimal(1234567.0) == "1,234,567"
    assert _fmt_report_decimal(-98765432.0) == "-98,765,432"
    assert _fmt_report_decimal(0.00001234) == "0.00001234"
    assert _fmt_report_decimal(0.0) == "0" and _fmt_report_decimal(-0.0) == "0"
    assert _fmt_report_decimal(float("nan")) == ""

    answer_scoped = {
        "verdict": "SCOPED",
        "estimands": [
            {
                "estimand_id": "big_averted",
                "scenario": "strategy_a",
                "comparator": "baseline",
                "status": "produced",
                "reason": None,
                "point": 1234567.0,
                "ci_low": 987654.0,
                "ci_high": 1567890.0,
            },
            {
                "estimand_id": "tiny_rate_shift",
                "scenario": "strategy_a",
                "comparator": "baseline",
                "status": "produced",
                "reason": None,
                "point": 0.00001234,
                "ci_low": 0.00001,
                "ci_high": 0.00002,
            },
            {
                "estimand_id": "unavail_est",
                "scenario": "strategy_a",
                "comparator": "baseline",
                "status": "not_produced",
                "reason": "zero_comparator_denominator",
                "point": None,
                "ci_low": None,
                "ci_high": None,
            },
        ],
        "scalar_outputs": {
            "large_gain": {"point": 1234567.0, "ci_low": 1000000.0, "ci_high": 1500000.0, "unit": "events"},
            "large_neg": {"point": -98765432.0, "ci_low": -99000000.0, "ci_high": -98000000.0, "unit": "cost"},
            "tiny_prob": {"point": 0.00001234, "ci_low": 0.00001, "ci_high": 0.00002, "unit": "rate"},
        },
    }
    report_scoped = augment_report_with_traceability("# Brief", answer_scoped, None)
    assert "## Host-Verified Policy Estimands" in report_scoped
    assert "1,234,567 [987,654, 1,567,890]" in report_scoped
    assert "-98,765,432" in report_scoped
    assert "0.00001234" in report_scoped
    assert "| `unavail_est` | `strategy_a` vs `baseline` | NOT_PRODUCED | zero_comparator_denominator |" in report_scoped
    assert re.search(r"\d[eE][+-]\d", report_scoped) is None

    # 4. WITHHELD verdict: Host-Verified Policy Estimands shows WITHHELD with ZERO numeric leak!
    answer_withheld = {
        "verdict": "WITHHELD",
        "estimands": answer_scoped["estimands"],
        "scalar_outputs": {},
    }
    report_withheld = augment_report_with_traceability("# Withheld Study", answer_withheld, None)
    assert "## Host-Verified Policy Estimands" in report_withheld
    assert "| `big_averted` | `strategy_a` vs `baseline` | WITHHELD | withheld |" in report_withheld
    assert "| `unavail_est` | `strategy_a` vs `baseline` | WITHHELD | withheld |" in report_withheld
    for leaked in ("1234567", "1,234,567", "987654", "987,654", "1567890", "1,567,890", "0.00001234"):
        assert leaked not in report_withheld, f"WITHHELD estimands leaked numeric value {leaked!r}"

    # 5. End-to-end assemble_dmb_export_bundle carries estimands into answer.json & report_md cleanly.
    bundle_scoped = assemble_dmb_export_bundle({
        "host_dec": {"verdict": "SCOPED", "claim_tiers": {"C1": "DIRECTIONAL"}, "committed_digest": "sha256:abc123"},
        "final_state": "PUBLISHED",
        "ho_rcpt": {"committed_digest": "sha256:abc123", "cea_summary": cea, "holdout_report": {"pooled_wape": 0.08}},
        "s2a_rcpt": {},
        "host_nums": tokens,
        "scen_info": (scen_map, True),
        "brief_text": "# Published Brief",
    })
    assert len(bundle_scoped["answer"]["estimands"]) == 2
    assert "## Host-Verified Policy Estimands" in bundle_scoped["report_md"]
    assert "1,234,567" in bundle_scoped["report_md"]
    assert "zero_comparator_denominator" in bundle_scoped["report_md"]

    bundle_withheld = assemble_dmb_export_bundle({
        "host_dec": {"verdict": "WITHHELD", "claim_tiers": {"C1": "WITHHELD"}, "committed_digest": "sha256:abc123"},
        "final_state": "PUBLISHED",
        "ho_rcpt": {"committed_digest": "sha256:abc123", "cea_summary": cea, "holdout_report": {"pooled_wape": 0.08}},
        "s2a_rcpt": {},
        "host_nums": tokens,
        "scen_info": (scen_map, True),
        "brief_text": "# Withheld Brief",
    })
    est_section = bundle_withheld["report_md"].split("## Host-Verified Policy Estimands", 1)[1].split("\n## ", 1)[0]
    assert "| `averted_total_deaths` | `strategy_a` vs `baseline` | WITHHELD | withheld |" in est_section
    assert "1,234,567" not in est_section and "1234567" not in est_section
    wh_ans = bundle_withheld["answer"]
    assert "averted_total_deaths" not in wh_ans["scalar_outputs"]
    assert "strategy_a_averted_total_deaths" not in wh_ans["scalar_outputs"]
    assert "averted_total_deaths" not in wh_ans["scenarios"].get("strategy_a", {})
    assert all(
        r["status"] == "withheld" and r["point"] is None and r["ci_low"] is None and r["ci_high"] is None
        for r in wh_ans["estimands"]
    )
    assert not any(
        k.startswith("R:est:") and k.rsplit(":", 1)[-1] in ("point", "lo", "hi")
        for k in wh_ans["host_numbers"]
    )
    assert "R:scen:strategy_a:averted_total_deaths:point" not in wh_ans["host_numbers"]
    assert math.isfinite(expected_averted)


def test_v534_audit_hardening_stratum_withheld_and_standalone_parity(tmp_path: Path) -> None:
    """Lock in all P0/P1/P2 adversarial audit fixes: stratum additivity, WITHHELD redaction, and standalone repro parity."""
    from types import SimpleNamespace
    from v3.error_codes import StudyVerdict
    from v3.host_brief import render_host_numbers
    from v3.lib.dmb_format import run_dmb_repro_offline
    from v3.lib.v5_audit_helpers import render_host_reproduce_source
    from v3.v5_spec import _parse_shared_cfg

    # 1. ManifestV2 rejects estimand_id colliding with target_id or default contrast names.
    t_deaths = TargetSpec("deaths", "health_flow", health_direction="burden")
    for bad_eid in ("deaths", "deaths_averted_net", "deaths_pct_reduction_net", "incremental_deaths", "deaths_pct_change"):
        with pytest.raises(SchemaError, match="collides"):
            _make_manifest(
                targets=(t_deaths,),
                estimands=(EstimandSpec(bad_eid, "deaths", "strategy_a", reducer="sum", contrast="difference"),),
            )

    # 2. Quoted numeric discount_rate / periods_per_year stay accepted in v5_spec.
    shared_cfg, _ = _parse_shared_cfg({"discount_rate": "0.05", "periods_per_year": "12"}, True, {})
    assert shared_cfg["discount_rate"] == pytest.approx(0.05)
    assert shared_cfg["periods_per_year"] == pytest.approx(12.0)

    # 3. Stratified additive target sums strata BEFORE temporal snapshot/mean/last (not averaging strata!).
    manifest = _make_manifest(
        targets=(
            TargetSpec("deaths", "health_flow", health_direction="burden"),
            TargetSpec("gain", "health_flow"),
            TargetSpec("rate_pct", "observable", aggregation="last"),
            TargetSpec("min_state", "conservation", conservation_role="min_state"),
            TargetSpec("x_y", "observable", aggregation="last"),
            TargetSpec("x-y", "observable", aggregation="last"),
        ),
        estimands=(
            EstimandSpec("deaths_end_snap", "deaths", "strategy_a", reducer="snapshot", period_end=2.0),
            EstimandSpec("deaths_end_last", "deaths", "strategy_a", reducer="last", period_end=2),
            EstimandSpec("deaths_mean_yr", "deaths", "strategy_a", reducer="mean"),
            EstimandSpec("gain_rel", "gain", "strategy_a", reducer="sum", contrast="relative_reduction", comparator="baseline"),
            EstimandSpec("bad_kind_est", "deaths", "strategy_a", reducer="sum", period_end="2025"),
            EstimandSpec("state_at_end", "min_state", "strategy_a", reducer="snapshot"),
            EstimandSpec(
                "neg_rel", "x_y", "strategy_a", reducer="last", contrast="relative_reduction",
                comparator="baseline", direction="benefit",
            ),
        ),
    )
    rows_raw = []
    for d in (0, 1):
        for p in (1, 2):
            for st, mult in (("north", 2.0), ("south", 8.0)):
                # baseline deaths per period: north=2*(1+d) + south=8*(1+d) = 10*(1+d)
                # strategy_a deaths per period: north=1*(1+d) + south=4*(1+d) = 5*(1+d)
                rows_raw.append({
                    "scenario": "baseline", "draw_id": d, "seed": 0, "period": p, "stratum": st,
                    "deaths": mult * (1 + d), "gain": 50.0, "rate_pct": 40.0 if st == "north" else 60.0,
                    "min_state": 0.5 if st == "north" else 2.0, "x_y": -100.0, "x-y": 7.0,
                })
                rows_raw.append({
                    "scenario": "strategy_a", "draw_id": d, "seed": 0, "period": p, "stratum": st,
                    "deaths": 0.5 * mult * (1 + d), "gain": 60.0, "rate_pct": 50.0 if st == "north" else 70.0,
                    "min_state": 0.25 if st == "north" else 1.5, "x_y": -80.0, "x-y": 9.0,
                })
    scen_df = pd.DataFrame(rows_raw)
    s_df, cea, viols = summarize_scenarios(
        scen_df, manifest, baseline_scenario="baseline", discount_rate=0.0, expected_scenarios=("baseline", "strategy_a"),
    )
    assert not viols
    est_by_id = {r["estimand_id"]: r for r in cea["estimands"]}
    # Stratified additive snapshot (period_end=2.0 float on int periods!): 5*1=5 (d=0), 5*2=10 (d=1) -> median 7.5 (NOT 3.75!).
    assert est_by_id["deaths_end_snap"]["status"] == "produced"
    assert est_by_id["deaths_end_snap"]["point"] == pytest.approx(7.5)
    assert est_by_id["deaths_end_last"]["point"] == pytest.approx(7.5)
    assert est_by_id["deaths_mean_yr"]["point"] == pytest.approx(7.5)
    # `gain` direction = True -> (120-100)/|100|*100 = +20.0%
    assert est_by_id["gain_rel"]["point"] == pytest.approx(20.0)
    # Negative comparator (-100 -> -80, benefit): (-80 - (-100))/|-100|*100 = +20.0% (NOT -20.0%!)
    assert est_by_id["neg_rel"]["point"] == pytest.approx(20.0)
    # Cross-kind ISO bound on integer periods -> period_kind_mismatch
    assert est_by_id["bad_kind_est"]["status"] == "not_produced"
    assert est_by_id["bad_kind_est"]["reason"] == "period_kind_mismatch"
    assert est_by_id["state_at_end"]["source_kind"] == "conservation"

    # 4. render_host_numbers redacts estimand numbers completely on WITHHELD verdict.
    app_wh = tmp_path / "app_wh"
    (app_wh / "output").mkdir(parents=True)
    fake_ho = SimpleNamespace(
        committed_digest="sha256:testwh",
        holdout_looks=1,
        decision=SimpleNamespace(verdict=StudyVerdict.WITHHELD, stage2a_unlock_allowed=True, claim_tiers={}),
        holdout_report={},
        scenarios_rows=s_df.to_dict(orient="records"),
        cea_summary=cea,
    )
    hn_path = render_host_numbers(app_wh, fake_ho)
    hn_wh = json.loads(hn_path.read_text(encoding="utf-8"))
    assert hn_wh["R:est:deaths_end_snap:status"] == "withheld"
    assert "R:est:deaths_end_snap:point" not in hn_wh
    assert "R:scen:strategy_a:deaths_end_snap:point" not in hn_wh

    # 5. Full byte-level answer.json parity between run_dmb_repro_offline and standalone no-v3 reproduce.py
    #    for BOTH SCOPED and WITHHELD verdicts!
    for verdict in ("SCOPED", "WITHHELD"):
        app_p = tmp_path / f"repro_{verdict.lower()}"
        (app_p / "model" / "_dmb_repro").mkdir(parents=True)
        (app_p / "data_collected").mkdir(parents=True)
        (app_p / "output").mkdir(parents=True)
        (app_p / "data_collected" / "observations.csv").write_text("period,deaths\n0,10\n", encoding="utf-8")
        (app_p / "model" / "__init__.py").write_text("", encoding="utf-8")
        (app_p / "model" / "interface.py").write_text(
            "import pandas as pd\n"
            "def forecast_batch(draws, data, *, origin, horizon, scenarios, seeds, overrides=None):\n"
            "    rows = []\n"
            "    for did in range(len(draws)):\n"
            "        for sc in scenarios:\n"
            "            for p in (1, 2):\n"
            "                for st, m in (('north', 2.0), ('south', 8.0)):\n"
            "                    scale = 1.0 if sc == 'baseline' else 0.5\n"
            "                    rows.append({\n"
            "                        'scenario': sc, 'draw_id': did, 'seed': 0, 'period': p, 'stratum': st,\n"
            "                        'deaths': scale * m * (1 + did),\n"
            "                        'gain': 50.0 if sc == 'baseline' else 60.0,\n"
            "                        'rate_pct': (40.0 if st == 'north' else 60.0) + (0.0 if sc == 'baseline' else 10.0),\n"
            "                        'min_state': 0.5 if st == 'north' else 2.0,\n"
            "                        'x_y': -100.0 if sc == 'baseline' else -80.0,\n"
            "                        'x-y': 7.0 if sc == 'baseline' else 9.0,\n"
            "                    })\n"
            "    return pd.DataFrame(rows)\n",
            encoding="utf-8",
        )
        (app_p / "model" / "_dmb_repro" / "manifest.yaml").write_text(yaml.safe_dump(manifest.to_dict()), encoding="utf-8")
        (app_p / "model" / "_dmb_repro" / "draws.csv").write_text("hypothesis_id,alpha\nh1,1.0\nh1,2.0\n", encoding="utf-8")
        repro_cfg = {
            "schema_version": 2, "published": True, "is_deep": True,
            "holdout_origin": 0, "holdout_horizon": 2,
            "scenarios": ["baseline", "strategy_a"], "baseline_scenario": "baseline",
            "discount_rate": 0.0, "periods_per_year": 1.0, "driver_mode": "frozen_at_origin",
            "answer_meta": {
                "schema_version": 2, "pipeline": "v5", "final_state": "PUBLISHED",
                "verdict": verdict, "study_verdict": verdict, "committed_digest": "sha256:par1",
                "post_export_bundle_digest": "sha256:par1", "claim_tiers": {}, "holdout_metrics": {},
                "decisions": {}, "scope_declarations": [], "blocking_violations": [], "open_pivotal_count": 0,
                "host_numbers": {
                    "R:decision:verdict": verdict,
                    "R:est:deaths_end_snap:point": 7.5,
                    "R:est:deaths_end_snap:status": "produced",
                    "R:scen:strategy_a:deaths_end_snap:point": 7.5,
                },
                "host_decision_meta": {"verdict": verdict},
            },
        }
        (app_p / "model" / "_dmb_repro" / "repro_config.json").write_text(json.dumps(repro_cfg), encoding="utf-8")
        repro_py = app_p / "model" / "reproduce.py"
        repro_py.write_text(render_host_reproduce_source(True), encoding="utf-8")

        out_v3 = tmp_path / f"out_v3_{verdict.lower()}"
        saved_path = list(sys.path)
        try:
            ans_v3 = run_dmb_repro_offline(app_p, out_v3, app_p / "data_collected")
        finally:
            sys.path[:] = saved_path
            for mod_k in [m for m in list(sys.modules) if m == "model" or m.startswith("model.")]:
                del sys.modules[mod_k]

        out_sa = tmp_path / f"out_sa_{verdict.lower()}"
        # Execute standalone reproduce.py with v3 blocked from import!
        cmd = [
            sys.executable, "-c",
            "import sys, runpy\n"
            "class _Block:\n"
            "    def find_spec(self, n, p, t=None):\n"
            "        if n == 'v3' or n.startswith('v3.'): raise ModuleNotFoundError(n)\n"
            "sys.meta_path.insert(0, _Block())\n"
            f"runpy.run_path({str(repro_py)!r}, run_name='__main__')\n",
        ]
        env = {**os.environ, "DMB_OUT_DIR": str(out_sa), "DMB_DATA_DIR": str(app_p / "data_collected")}
        proc = subprocess.run(cmd, env=env, capture_output=True, text=True, check=False)
        assert proc.returncode == 0, f"standalone reproduce.py failed ({verdict}): {proc.stderr}"
        ans_sa = json.loads((out_sa / "answer.json").read_text(encoding="utf-8"))

        assert ans_sa["scenarios"] == ans_v3["scenarios"]
        assert ans_sa["scalar_outputs"] == ans_v3["scalar_outputs"]
        assert ans_sa["estimands"] == ans_v3["estimands"]
        assert ans_sa["host_numbers"] == ans_v3["host_numbers"]
        assert "state_at_end" not in ans_sa["scalar_outputs"]
        assert "strategy_a_state_at_end" not in ans_sa["scalar_outputs"]
        if verdict == "WITHHELD":
            assert "deaths_end_snap" not in ans_sa["scalar_outputs"]
            assert "strategy_a_deaths_end_snap" not in ans_sa["scalar_outputs"]
            assert "deaths_end_snap" not in ans_sa["scenarios"].get("strategy_a", {})
            assert all(r["status"] == "withheld" and r["point"] is None for r in ans_sa["estimands"])
            assert "R:est:deaths_end_snap:point" not in ans_sa["host_numbers"]
            assert "R:scen:strategy_a:deaths_end_snap:point" not in ans_sa["host_numbers"]
        else:
            assert ans_sa["scalar_outputs"]["deaths_end_snap"]["point"] == pytest.approx(7.5)
            assert ans_sa["scalar_outputs"]["gain_rel"]["point"] == pytest.approx(20.0)
            assert ans_sa["scalar_outputs"]["neg_rel"]["point"] == pytest.approx(20.0)
            # Sorted collision order: `x-y` sorts BEFORE `x_y` in ASCII ('-'=45 < '_'=95), matching both paths!
            assert ans_sa["scalar_outputs"]["strategy_a_x_y"]["point"] == ans_v3["scalar_outputs"]["strategy_a_x_y"]["point"]
            bad_r = next(r for r in ans_sa["estimands"] if r["estimand_id"] == "bad_kind_est")
            assert bad_r["status"] == "not_produced" and bad_r["reason"] == "period_kind_mismatch"
