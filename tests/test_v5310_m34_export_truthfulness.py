"""Regression tests for M3.4 PR A: Export & reproducibility truthfulness (zero domain literals)."""
from __future__ import annotations

import csv
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from v3.host_cea import summarize_scenarios
from v3.lib.dmb_format import (
    assemble_dmb_export_bundle,
    build_calibration_fit_rows,
    build_calibration_json,
    build_dmb_bibliography,
    run_dmb_repro_offline,
)
from v3.lib.v5_audit_helpers import is_host_authored_reproduce_py, render_host_reproduce_source
from v3.schema import EngineSpec, EstimandSpec, HypothesisRef, ManifestV2, ParameterSpec, SchemaError, TargetSpec


def test_m34a_rolling_split_isolation_and_holdout_validation() -> None:
    """Rolling diagnostics remain split='rolling' (never 'val') and never leak into holdout_validation."""
    s2a = {
        "train_report": {
            "pooled_wape": 0.12,
            "fit_rows": [{"period": 2019, "stratum": "A", "metric": "cases", "observed": 10.0, "modeled": 11.0}],
        },
        "rolling_report": {
            "pooled_wape": 1.85,
            "fit_rows": [{"period": 2020, "stratum": "A", "metric": "cases", "observed": 10.0, "modeled": 28.5}],
        },
    }
    ho = {
        "holdout_report": {
            "pooled_wape": 0.42,
            "coverage_95": 0.95,
            "mean_crps": 1.2,
            "persistence_wape": 0.80,
            "fit_rows": [{"period": 2021, "stratum": "A", "metric": "cases", "observed": 10.0, "modeled": 14.2}],
        },
    }
    rows = build_calibration_fit_rows(s2a, ho, published=True)
    assert [r["split"] for r in rows] == ["train", "rolling", "holdout"]
    assert all(r["split"] != "val" for r in rows)

    cal = build_calibration_json(s2a, ho, {}, published=True)
    assert set(cal["splits"]) == {"train", "rolling", "holdout"}
    assert set(cal["holdout_validation"]) == {"holdout"}
    assert cal["holdout_validation"]["holdout"]["wape"] == pytest.approx(0.42)
    assert cal["splits"]["rolling"]["pooled_wape"] == pytest.approx(1.85)


def test_m34a_additive_cross_strata_benchmarks_complete_support_and_precision() -> None:
    """Across-strata {metric}_{period} aggregates use full float64 precision and require complete authoritative support."""
    s2a = {
        "train_report": {
            "fit_rows": [
                # High-magnitude float64 values that would lose precision if rounded to .8g before summing
                {"period": 2020, "stratum": "S1", "metric": "cases", "observed": 100000001.0, "modeled": 100000001.0},
                {"period": 2020, "stratum": "S2", "metric": "cases", "observed": 2.0, "modeled": 2.0},
                {"period": 2020, "stratum": "S1", "metric": "rate_pct", "observed": 10.0, "modeled": 12.0},
                {"period": 2020, "stratum": "S2", "metric": "rate_pct", "observed": 30.0, "modeled": 28.0},
                {"period": 2020, "stratum": "S1", "metric": "untyped_cnt", "observed": 5.0, "modeled": 5.0},
                {"period": 2020, "stratum": "S2", "metric": "untyped_cnt", "observed": 7.0, "modeled": 7.0},
                # Partial support in 2021 (only S1 present) -> must NOT emit cases_2021
                {"period": 2021, "stratum": "S1", "metric": "cases", "observed": 9.0, "modeled": 8.0},
                # Mixed-split 2022 (S1 in train, S2 in rolling) -> must NOT sum across splits
                {"period": 2022, "stratum": "S1", "metric": "cases", "observed": 4.0, "modeled": 4.0},
            ],
        },
        "rolling_report": {
            "fit_rows": [
                {"period": 2022, "stratum": "S2", "metric": "cases", "observed": 6.0, "modeled": 6.0},
            ],
        },
    }
    manifest_dict = {
        "targets": [
            {"target_id": "cases", "kind": "observable", "aggregation": "sum"},
            {"target_id": "rate_pct", "kind": "observable", "aggregation": "mean"},
            {"target_id": "untyped_cnt", "kind": "observable"},
        ],
    }
    cal = build_calibration_json(s2a, None, {}, published=True, manifest_dict=manifest_dict, expected_strata=("S1", "S2"))
    eb = cal["empirical_benchmarks"]

    # Full float64 precision preserved (100000001 + 2 == 100000003, NOT 100000002 from .8g rounding!)
    assert eb["2020|S1|cases"] == {"observed": 100000001.0, "modeled": 100000001.0}
    assert eb["2020|S2|cases"] == {"observed": 2.0, "modeled": 2.0}
    assert eb["cases_2020"] == {"observed": 100000003.0, "modeled": 100000003.0, "aggregation": "sum_of_stratum_medians"}

    # Non-additive, untyped, partial-support, and cross-split periods MUST NOT aggregate
    assert "rate_pct_2020" not in eb
    assert "untyped_cnt_2020" not in eb
    assert "cases_2021" not in eb
    assert "cases_2022" not in eb

    # Authoritative stratum support (3rd stratum S3 always missing from fit_rows) blocks false aggregate
    cal_3st = build_calibration_json(
        s2a, None, {}, published=True, manifest_dict=manifest_dict, expected_strata=("S1", "S2", "S3"),
    )
    assert "cases_2020" not in cal_3st["empirical_benchmarks"]

    # Raw fit_rows containing a 3rd stratum S3 with NaN observed throughout ALSO blocks false aggregate without expected_strata
    s2a_nan3 = {
        "train_report": {
            "fit_rows": [
                {"period": 2020, "stratum": "S1", "metric": "cases", "observed": 10.0, "modeled": 10.0},
                {"period": 2020, "stratum": "S2", "metric": "cases", "observed": 20.0, "modeled": 20.0},
                {"period": 2020, "stratum": "S3", "metric": "cases", "observed": float("nan"), "modeled": 5.0},
            ],
        },
    }
    cal_nan3 = build_calibration_json(s2a_nan3, None, {}, published=True, manifest_dict=manifest_dict)
    assert "cases_2020" not in cal_nan3["empirical_benchmarks"]

    # End-to-end assemble_dmb_export_bundle forwards ctx["strata"] to build_calibration_json
    bundle = assemble_dmb_export_bundle({
        "host_dec": {"verdict": "CERTIFIED", "committed_digest": "sha256:abc"},
        "final_state": "PUBLISHED",
        "s2a_rcpt": s2a,
        "ho_rcpt": {"committed_digest": "sha256:abc"},
        "host_nums": {},
        "scen_info": ({}, True),
        "manifest_dict": manifest_dict,
        "strata": ["S1", "S2", "S3"],
    })
    assert "cases_2020" not in bundle["calibration_json"]["empirical_benchmarks"]


def test_m34a_bibliography_uses_declared_value_via_real_manifest_never_midpoint() -> None:
    """Real ManifestV2.to_dict() preserves parameter value (incl. 0.0); bibliography never fabricates 0.5*(lower+upper)."""
    man = ManifestV2(
        schema_version=2,
        engine=EngineSpec(kind="deterministic_ode", discretization="fixed_dt", probe_replicates=1),
        targets=(TargetSpec("cases", "observable"),),
        parameters=(
            ParameterSpec("fixed_with_val", "fixed_assumption", lower=0.01, upper=0.10, value=0.02, evidence_ref="10.1000/a.01"),
            ParameterSpec("fixed_zero_val", "fixed_assumption", lower=0.0, upper=0.10, value=0.0, evidence_ref="10.1000/a.02"),
            ParameterSpec("bounds_only_no_val", "calibrated", lower=0.01, upper=0.10),
            ParameterSpec("calibrated_with_draws", "calibrated", lower=0.01, upper=0.10, value=0.02),
        ),
        active_hypotheses=(HypothesisRef(id="H1", weight=1.0, posterior_path="output/p.npz", inference_kind="mcmc"),),
        rejected_hypotheses=(),
    )
    manifest_dict = man.to_dict()
    evidence_rows = [
        {"parameter": "bounds_only_no_val", "value": "0.025", "unit": "prob", "source_url_or_doi": "10.1000/real.ev.01"},
    ]
    draws_summary = {
        "calibrated_with_draws": {"median": 0.037, "ci_low": 0.02, "ci_high": 0.06, "sd": 0.01},
    }
    bib = build_dmb_bibliography({}, evidence_rows, manifest_dict, draws_summary)
    by_name = {p["name"]: p for p in bib["parameters"]}

    assert by_name["fixed_with_val"]["value"] == pytest.approx(0.02)
    assert by_name["fixed_zero_val"]["value"] == pytest.approx(0.0)
    assert by_name["calibrated_with_draws"]["value"] == pytest.approx(0.037)
    # bounds_only_no_val has no draws & no manifest value -> NOT fabricated as 0.055, literature row preserved!
    assert by_name["bounds_only_no_val"]["value"] == pytest.approx(0.025)
    assert by_name["bounds_only_no_val"]["source_doi"] == "10.1000/real.ev.01"


def test_m34a_signed_contrasts_collisions_and_round_trip_float_bits(tmp_path: Path) -> None:
    """Negative contrasts preserved under *_net, generated contrast collisions rejected, and draws round-trip bit-exactly."""
    # 1. Generated-to-generated contrast collision rejected structurally in ManifestV2
    with pytest.raises(SchemaError, match="duplicate identifier"):
        ManifestV2(
            schema_version=2,
            engine=EngineSpec(kind="deterministic_ode", discretization="fixed_dt", probe_replicates=1),
            targets=(
                TargetSpec("incremental_x", "health_flow", health_direction="burden"),
                TargetSpec("x_averted_net", "health_flow", health_direction="benefit"),
            ),
            parameters=(ParameterSpec(name="theta", role="calibrated", lower=0.0, upper=1.0),),
            active_hypotheses=(HypothesisRef(id="H1", weight=1.0, posterior_path="output/p.npz", inference_kind="mcmc"),),
            rejected_hypotheses=(),
        )

    man = ManifestV2(
        schema_version=2,
        engine=EngineSpec(kind="deterministic_ode", discretization="fixed_dt", probe_replicates=1),
        targets=(TargetSpec("burden", "health_flow", health_direction="burden"),),
        parameters=(ParameterSpec(name="theta", role="calibrated", lower=0.0, upper=1.0),),
        active_hypotheses=(HypothesisRef(id="H1", weight=1.0, posterior_path="output/p.npz", inference_kind="mcmc"),),
        rejected_hypotheses=(),
        # Explicit builder estimand named 'burden_averted' is now free and non-colliding!
        estimands=(EstimandSpec("burden_averted", "burden", "worse_arm", reducer="sum", contrast="difference"),),
    )
    rows = []
    for d in range(4):
        rows.append({"scenario": "baseline", "draw_id": d, "seed": 0, "period": 1, "burden": 100.0})
        rows.append({"scenario": "worse_arm", "draw_id": d, "seed": 0, "period": 1, "burden": 140.0})
    s_df, _, viols = summarize_scenarios(
        pd.DataFrame(rows), man, baseline_scenario="baseline", discount_rate=0.0, expected_scenarios=("baseline", "worse_arm"),
    )
    assert viols == []
    rec_av = s_df.loc[(s_df["scenario"] == "worse_arm") & (s_df["target_id"] == "burden_averted_net")].iloc[0]
    rec_pc = s_df.loc[(s_df["scenario"] == "worse_arm") & (s_df["target_id"] == "burden_pct_reduction_net")].iloc[0]
    assert float(rec_av["point"]) == pytest.approx(-40.0)
    assert float(rec_pc["point"]) == pytest.approx(-40.0)
    assert "net" in rec_av["target_id"] and "burden_averted" in rec_av["target_id"]
    assert "net" in rec_pc["target_id"] and "burden_pct_reduction" in rec_pc["target_id"]

    # 2. Bit-exact IEEE-754 float round-trip test (exact regression for float-view RNG seeding in standalone reproduce.py)
    ws = tmp_path / "bit_exact_ws"
    (ws / "model" / "_dmb_repro").mkdir(parents=True)
    (ws / "data_collected").mkdir(parents=True)
    pd.DataFrame({"period": [2020], "burden": [100.0]}).to_csv(ws / "data_collected" / "observations.csv", index=False)

    # Pick IEEE-754 floats that suffer 1-ULP drift under pandas 2.x default C CSV parser (pandas 3+ defaults to round_trip)
    rng = np.random.default_rng(2026)
    cand_vals = rng.uniform(0.05, 0.95, size=256).tolist()
    probe_csv = tmp_path / "probe_default.csv"
    pd.DataFrame({"theta": cand_vals}).to_csv(probe_csv, index=False)
    default_parsed = pd.read_csv(probe_csv)["theta"].to_numpy(dtype=np.float64)
    drifted = [
        float(v) for v, dv in zip(cand_vals, default_parsed)
        if int(np.float64(v).view(np.uint64)) != int(np.float64(dv).view(np.uint64))
    ]
    if int(pd.__version__.split(".", 1)[0]) < 3:
        assert drifted, "Expected pandas 2.x default CSV parser to drift >=1 IEEE-754 float without round_trip"
    tricky_vals = drifted[:4] if drifted else cand_vals[:4]
    expected_bits = [int(np.float64(v).view(np.uint64)) for v in tricky_vals]
    draws_df = pd.DataFrame({"theta": tricky_vals})
    for fn in ("draws.csv", "train_draws.csv", "rolling_draws.csv"):
        draws_df.to_csv(ws / "model" / "_dmb_repro" / fn, index=False)

    # Raise explicit ValueError (never assert) so python -O enforces the exact same bit invariant!
    (ws / "model" / "interface.py").write_text(
        "import numpy as np\n"
        "import pandas as pd\n"
        f"EXPECTED_BITS = {expected_bits!r}\n"
        "def forecast_batch(draws, data, origin, horizon, scenarios, seeds, overrides=None):\n"
        "    got_bits = [int(np.float64(v).view(np.uint64)) for v in draws['theta'].to_numpy(dtype=np.float64)]\n"
        "    if got_bits != EXPECTED_BITS:\n"
        "        raise ValueError(f'1-ULP float drift: {got_bits} != {EXPECTED_BITS}')\n"
        "    rows = []\n"
        "    for sc in scenarios:\n"
        "        val = 100.0 if sc == 'baseline' else 140.0\n"
        "        for d_idx in range(len(draws)):\n"
        "            rows.append({'scenario': sc, 'draw_id': d_idx, 'seed': 0, 'period': int(origin) + 1, 'burden': val})\n"
        "    return pd.DataFrame(rows)\n",
        encoding="utf-8",
    )
    repro_src = render_host_reproduce_source(True)
    assert 'float_precision="round_trip"' in repro_src
    repro_p = ws / "model" / "reproduce.py"
    repro_p.write_text(repro_src, encoding="utf-8")
    assert is_host_authored_reproduce_py(repro_p, ws / "model")

    (ws / "model" / "_dmb_repro" / "manifest.yaml").write_text(yaml.safe_dump(man.to_dict(), sort_keys=False), encoding="utf-8")
    rcfg = {
        "schema_version": 2, "published": True, "is_deep": True,
        "train_origin": 2020, "train_horizon": 1,
        "holdout_origin": 2020, "holdout_horizon": 1,
        "scenarios": ["baseline", "worse_arm"], "baseline_scenario": "baseline",
        "discount_rate": 0.0, "periods_per_year": 1.0,
        "driver_mode": "frozen_at_origin", "allowed_realized_drivers": None,
        "scored_targets": ["burden"], "policy_information_cutoff": 2020,
        "cea_spec": None,
        "answer_meta": {
            "schema_version": 2, "pipeline": "v5", "final_state": "PUBLISHED", "verdict": "CERTIFIED",
            "study_verdict": "CERTIFIED", "committed_digest": "sha256:test", "claim_tiers": {},
            "holdout_metrics": {}, "decisions": {"primary_recommendation": "baseline"},
            "scope_declarations": ["ok"], "blocking_violations": [], "open_pivotal_count": 0, "host_numbers": {},
        },
    }
    (ws / "model" / "_dmb_repro" / "repro_config.json").write_text(json.dumps(rcfg), encoding="utf-8")

    # Library path (run_dmb_repro_offline)
    out_lib = tmp_path / "out_lib"
    ans_lib = run_dmb_repro_offline(ws, out_lib, ws / "data_collected")
    assert ans_lib["scalar_outputs"]["worse_arm_burden_averted_net"]["point"] == pytest.approx(-40.0)
    assert ans_lib["scalar_outputs"]["worse_arm_burden_pct_reduction_net"]["point"] == pytest.approx(-40.0)

    # Standalone no-v3 path under -O (exact DMB cleanroom container environment)
    out_std = tmp_path / "out_std"
    out_std.mkdir(parents=True)
    env = {**os.environ, "PYTHONPATH": "", "DMB_OUT_DIR": str(out_std), "DMB_DATA_DIR": str(ws / "data_collected"), "DMB_OFFLINE": "1"}
    proc = subprocess.run([sys.executable, "-O", str(repro_p)], cwd=str(ws), env=env, capture_output=True, text=True, timeout=60, check=False)
    assert proc.returncode == 0, f"standalone reproduce.py failed:\n{proc.stdout}\n{proc.stderr}"
    ans_std = json.loads((out_std / "answer.json").read_text(encoding="utf-8"))
    assert ans_std["scalar_outputs"] == ans_lib["scalar_outputs"]
    with (out_std / "scenarios.csv").open(encoding="utf-8") as fh:
        std_list = list(csv.DictReader(fh))
    std_keys = [(r["scenario"], r["metric"]) for r in std_list]
    assert std_keys.index(("worse_arm", "burden_averted_net")) < std_keys.index(("worse_arm", "burden"))
    std_rows = {(r["scenario"], r["metric"]): float(r["point"]) for r in std_list}
    assert std_rows[("worse_arm", "burden_averted_net")] == pytest.approx(-40.0)
    assert std_rows[("worse_arm", "burden_pct_reduction_net")] == pytest.approx(-40.0)

    # 3. Standalone reproduce.py ALSO rejects colliding default contrast names on hand-crafted manifest.yaml
    colliding_man = {
        "schema_version": 2,
        "engine": {"kind": "deterministic_ode", "discretization": "fixed_dt", "probe_replicates": 1},
        "targets": [
            {"target_id": "incremental_x", "kind": "health_flow", "health_direction": "burden"},
            {"target_id": "x_averted_net", "kind": "health_flow", "health_direction": "benefit"},
        ],
        "parameters": [{"name": "theta", "role": "calibrated", "lower": 0.0, "upper": 1.0}],
        "active_hypotheses": [{"id": "H1", "weight": 1.0, "posterior_path": "output/p.npz", "inference_kind": "mcmc"}],
        "rejected_hypotheses": [],
    }
    (ws / "model" / "_dmb_repro" / "manifest.yaml").write_text(yaml.safe_dump(colliding_man, sort_keys=False), encoding="utf-8")
    (ws / "model" / "interface.py").write_text(
        "import pandas as pd\n"
        "def forecast_batch(draws, data, origin, horizon, scenarios, seeds, overrides=None):\n"
        "    return pd.DataFrame([\n"
        "        {'scenario': sc, 'draw_id': d, 'seed': 0, 'period': int(origin) + 1, 'incremental_x': 10.0, 'x_averted_net': 20.0}\n"
        "        for sc in scenarios for d in range(len(draws))\n"
        "    ])\n",
        encoding="utf-8",
    )
    out_col = tmp_path / "out_col"
    out_col.mkdir(parents=True)
    env_col = {**env, "DMB_OUT_DIR": str(out_col)}
    p_col = subprocess.run([sys.executable, str(repro_p)], cwd=str(ws), env=env_col, capture_output=True, text=True, timeout=60, check=False)
    assert p_col.returncode != 0 and "Colliding default contrast name" in (p_col.stderr + p_col.stdout)


def test_m34b_scientific_prompt_contract_and_size_budget() -> None:
    """PR B encodes all 4 M3.4 domain-free scientific rules strictly within the 5,000 B cap."""
    from v3.prompts import v5_templates

    tpl_path = Path(__file__).resolve().parents[1] / "v3" / "prompts" / "v5_templates.py"
    raw = tpl_path.read_bytes()
    assert len(raw) <= 5000, f"v5_templates.py is {len(raw)} bytes > 5000"

    build_p = " ".join(v5_templates.V5_STAGE2A_BUILD_PROMPT.split())
    # 1. Like-for-like policy comparators
    assert "inherit comparator background" in build_p
    assert "observed series is not a policy comparator" in build_p
    # 2. Stable snake_case commissioned estimands & dual absolute/relative contrasts
    assert "snake_case IDs for task outputs" in build_p
    assert "`difference` and `relative_reduction`" in build_p
    # 3. Full remaining discounted lifetime outcome accrual
    assert "remaining discounted lifetime loss" in build_p
    # 4. Descriptive manifest parameter names + prior grounding + deterministic (draw_id, seed) RNG hygiene
    assert "descriptive names; ground priors in" in build_p
    assert "`(draw_id, seed)`, never raw float bits" in build_p
    # Preserve existing critic & closure guardrails (including explicit affected_claims in closure)
    critic_p = " ".join(v5_templates.V5_CROSS_FAMILY_CRITIC_PROMPT.split())
    closure_p = " ".join(v5_templates.V5_CRITIC_CLOSURE_PROMPT.split())
    assert "invalidates direction, ranking, or policy" in critic_p
    assert "Return `[]` if none." in critic_p
    assert "affected_claims" in closure_p
    assert "citing concrete repaired evidence" in closure_p
    assert "sensitivity runs never resolve" in closure_p
