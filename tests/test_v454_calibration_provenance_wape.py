"""Regression tests for v4.5.4 (#543, #544, #545, #546 + v4.5.3 verifier edge cases)."""
from __future__ import annotations

import csv
import hashlib
import json
import re
import shutil
import subprocess
import tempfile
import zipfile
from pathlib import Path

import pytest

from v3 import __version__
from v3._verifier.calibration import check_calibration_and_holdout
from v3._verifier.common import _is_superseded_hist_key
from v3.calibration_dashboard import (
    extract_workspace_payload,
    pack_run_bundle,
    render_html_string,
)
from v3.holdout_seal import calibration_state_digest
from v3.lib.acquire_scholarly import table_cell_locator
from v3.lib.fit_contract import (
    classify_stream_unit_group,
    compute_group_aware_wape,
    load_diagnostic_timeseries,
    load_observation_provenance,
    parse_calendar_bounds,
    write_diagnostic_timeseries,
    write_observation_provenance,
)


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _make_unlocked_app(tmp_path: Path, name: str = "run") -> tuple[Path, Path]:
    job_dir = tmp_path / name
    app_dir = job_dir / "app"
    log_dir = job_dir / "logs"
    (app_dir / "output").mkdir(parents=True, exist_ok=True)
    (app_dir / "data_collected").mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    (log_dir / "holdout_seal_ledger.json").write_text(
        json.dumps({"seal_status": "unlocked", "currently_sealed": False, "holdout_looks": 1}),
        encoding="utf-8",
    )
    return app_dir, log_dir


def _make_sealed_app(tmp_path: Path, name: str = "sealed_run") -> tuple[Path, Path]:
    job_dir = tmp_path / name
    app_dir = job_dir / "app"
    log_dir = job_dir / "logs"
    (app_dir / "output").mkdir(parents=True, exist_ok=True)
    (app_dir / "data_collected").mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    (log_dir / "holdout_seal_ledger.json").write_text(
        json.dumps({"seal_status": "sealed", "currently_sealed": True, "holdout_looks": 0}),
        encoding="utf-8",
    )
    return app_dir, log_dir


# ---------------------------------------------------------------------------
# Issue #543: Native time series + Fitted vs Diagnostic distinction
# ---------------------------------------------------------------------------


def test_543_calendar_bounds_irregular_and_non_calendar():
    m = parse_calendar_bounds("2016-01")
    assert m["is_calendar"] is True
    assert m["date_start"] == "2016-01-01" and m["date_end"] == "2016-01-31"
    assert m["cadence"] == "monthly"

    h1 = parse_calendar_bounds("2016-H1")
    assert h1["is_calendar"] is True
    assert h1["date_start"] == "2016-01-01" and h1["date_end"] == "2016-06-30"
    assert h1["span_years"] == pytest.approx(182.0 / 366.0, abs=1e-4)

    custom = parse_calendar_bounds("2017-Mar-Aug", date_start="2017-03-01", date_end="2017-08-31")
    assert custom["is_calendar"] is True
    assert custom["cadence"] == "semiannual"
    assert custom["t_start"] < custom["t_mid"] < custom["t_end"]

    yr = parse_calendar_bounds("2018")
    assert yr["t_start"] == 2018.0 and yr["t_end"] == 2019.0 and yr["t_mid"] == 2018.5

    seas = parse_calendar_bounds("Jan")
    assert seas["is_calendar"] is False
    assert seas["cadence"] == "seasonal_profile"


def test_543_diagnostic_timeseries_preserves_gaps_zeros_and_isolates_scoring(tmp_path: Path):
    app_dir, log_dir = _make_unlocked_app(tmp_path, "diag_run")
    _write_csv(
        app_dir / "output" / "calibration_fit.csv",
        ["period", "stratum", "metric", "split", "observed", "modeled", "ci_low", "ci_high", "units"],
        [
            {"period": "2016", "stratum": "all", "metric": "cases", "split": "train", "observed": 120, "modeled": 114, "ci_low": 90, "ci_high": 140, "units": "cases"},
            {"period": "2017", "stratum": "all", "metric": "cases", "split": "train", "observed": 140, "modeled": 136, "ci_low": 110, "ci_high": 165, "units": "cases"},
        ],
    )
    (app_dir / "output" / "calibration.json").write_text(
        json.dumps({
            "stream_metadata": {
                "train|cases|all": {
                    "units": "cases",
                    "source_cadence": "monthly",
                    "exported_resolution": "annual",
                    "entered_objective": True,
                    "likelihood_target": "annual_total_likelihood",
                    "aggregation_note": "Summed 12 monthly notifications into annual likelihood cell.",
                }
            }
        }),
        encoding="utf-8",
    )

    # Diagnostic sidecar at native mixed cadence with an explicit missing gap AND a reported zero
    write_diagnostic_timeseries(
        app_dir / "output" / "calibration_diagnostics_timeseries.csv",
        [
            {"period": "2016-01", "date_start": "2016-01-01", "date_end": "2016-01-31", "stratum": "all", "metric": "cases_monthly", "split": "train", "observed": 0, "modeled": 1.2, "ci_low": 0.0, "ci_high": 4.0, "is_missing": False, "entered_objective": False, "objective_target": "diagnostic_monthly_unscored", "units": "cases"},
            {"period": "2016-02", "date_start": "2016-02-01", "date_end": "2016-02-29", "stratum": "all", "metric": "cases_monthly", "split": "train", "observed": "", "modeled": 5.0, "ci_low": 1.0, "ci_high": 11.0, "is_missing": True, "missing_reason": "clinic_closure", "entered_objective": False, "objective_target": "diagnostic_monthly_unscored", "units": "cases"},
            {"period": "2016-H2", "date_start": "2016-07-01", "date_end": "2016-12-31", "stratum": "all", "metric": "cases_monthly", "split": "train", "observed": 80, "modeled": 76, "ci_low": 60, "ci_high": 95, "is_missing": False, "entered_objective": False, "objective_target": "diagnostic_monthly_unscored", "units": "cases"},
        ],
    )

    payload = extract_workspace_payload(app_dir, log_dir=log_dir)
    # Scored fit_summary untouched (only the 2 annual rows of cases)
    assert len(payload["fit_summary"]) == 1
    assert payload["fit_summary"][0]["n_obs"] == 2
    assert payload["fit_summary"][0]["legacy_recorded_resolution_only"] is False
    assert payload["fit_summary"][0]["source_cadence"] == "monthly"
    assert payload["fit_summary"][0]["exported_resolution"] == "annual"
    # Train WAPE computed ONLY on scored fitted rows (|114-120|+|136-140|)/(120+140)=10/260
    assert payload["wape_summary"]["train"] == pytest.approx(10.0 / 260.0, abs=1e-4)

    # Diagnostic sidecar preserved cleanly with gaps != zeros
    diag = payload["diagnostic_timeseries"]
    assert diag["present"] is True
    assert diag["legacy_recorded_resolution_only"] is False
    dser = diag["series"]["diag|train|cases_monthly|all"]
    assert dser["is_diagnostic"] is True
    assert dser["entered_objective"] is False
    assert dser["n_obs"] == 2
    assert dser["n_reported_zeros"] == 1
    assert dser["n_missing_gaps"] == 1
    assert dser["is_calendar_axis"] is True
    pts = dser["points"]
    assert pts[0]["obs"] == 0.0 and pts[0]["is_missing"] is False
    assert pts[1]["obs"] is None and pts[1]["is_missing"] is True and pts[1]["missing_reason"] == "clinic_closure"
    assert pts[2]["span_years"] > 0.49


def test_543_legacy_workspace_flags_recorded_resolution_only(tmp_path: Path):
    app_dir, log_dir = _make_unlocked_app(tmp_path, "legacy_run")
    _write_csv(
        app_dir / "output" / "calibration_fit.csv",
        ["period", "stratum", "metric", "split", "observed", "modeled", "ci_low", "ci_high"],
        [{"period": "2019", "stratum": "all", "metric": "cases", "split": "train", "observed": 50, "modeled": 48, "ci_low": 40, "ci_high": 60}],
    )
    payload = extract_workspace_payload(app_dir, log_dir=log_dir)
    assert payload["diagnostic_timeseries"]["present"] is False
    assert payload["diagnostic_timeseries"]["legacy_recorded_resolution_only"] is True
    assert payload["fit_summary"][0]["legacy_recorded_resolution_only"] is True


def test_543_holdout_seal_digest_allows_holdout_diag_append_but_blocks_preholdout_tamper(tmp_path: Path):
    app_dir, _ = _make_unlocked_app(tmp_path, "seal_diag")
    (app_dir / "output" / "calibration.json").write_text(json.dumps({"ess": 500}), encoding="utf-8")
    (app_dir / "output" / "stream_metadata.json").write_text(
        json.dumps({"train|cases|all": {"units": "cases", "source_cadence": "monthly"}}),
        encoding="utf-8",
    )
    diag_p = app_dir / "output" / "calibration_diagnostics_timeseries.csv"
    train_row = {
        "period": "2018-01", "stratum": "all", "metric": "cases", "split": "train",
        "observed": 10, "modeled": 11, "ci_low": 8, "ci_high": 15, "entered_objective": False,
    }
    write_diagnostic_timeseries(diag_p, [train_row])
    pre_dig = calibration_state_digest(app_dir)

    # Appending a Stage 2b holdout row preserves the pre-holdout digest
    holdout_row = {
        "period": "2020-01", "stratum": "all", "metric": "cases", "split": "holdout",
        "observed": 14, "modeled": 13, "ci_low": 9, "ci_high": 18, "entered_objective": False,
    }
    write_diagnostic_timeseries(diag_p, [train_row, holdout_row])
    assert calibration_state_digest(app_dir) == pre_dig

    # Mutating a pre-holdout diagnostic row trips digest verification
    tampered_train = dict(train_row, modeled=99)
    write_diagnostic_timeseries(diag_p, [tampered_train, holdout_row])
    assert calibration_state_digest(app_dir) != pre_dig

    # Restore diagnostic CSV and mutate stream_metadata.json -> trips digest verification
    write_diagnostic_timeseries(diag_p, [train_row, holdout_row])
    assert calibration_state_digest(app_dir) == pre_dig
    (app_dir / "output" / "stream_metadata.json").write_text(
        json.dumps({"train|cases|all": {"units": "cases", "scoring_role": "derived_summary"}}),
        encoding="utf-8",
    )
    assert calibration_state_digest(app_dir) != pre_dig


# ---------------------------------------------------------------------------
# Issue #544: Bidirectional observation <-> source provenance
# ---------------------------------------------------------------------------


def test_544_table_cell_locator_and_many_to_many_bidirectional_provenance(tmp_path: Path):
    app_dir, log_dir = _make_unlocked_app(tmp_path, "prov_run")
    src_csv = app_dir / "data_collected" / "surveillance_train.csv"
    src_csv.write_text("subregion,period,cases\nNorth,2018-01,11\nSouth,2018-01,2\n", encoding="utf-8")
    src_sha = _sha256(src_csv)

    tbl_rec = {
        "table_id": "T1",
        "caption": "Regional notifications",
        "headers": ["subregion", "period", "cases"],
        "rows": [["North", "2018-01", "11"], ["South", "2018-01", "2"]],
        "page": 4,
        "source_file": "surveillance_train.csv",
    }
    loc_north = table_cell_locator(tbl_rec, 0, "cases")
    loc_south = table_cell_locator(tbl_rec, 1, "cases")
    assert loc_north["col_name"] == "cases" and loc_north["raw_value"] == "11" and loc_north["page"] == 4
    assert loc_south["row_index"] == 1 and loc_south["raw_value"] == "2"

    _write_csv(
        app_dir / "output" / "calibration_fit.csv",
        ["period", "stratum", "metric", "split", "observed", "modeled", "ci_low", "ci_high", "obs_id"],
        [
            {"period": "2018-01", "stratum": "all", "metric": "cases", "split": "train", "observed": 13, "modeled": 12.5, "ci_low": 9, "ci_high": 17, "obs_id": "obs_2018_01"},
            {"period": "2018-02", "stratum": "all", "metric": "cases", "split": "train", "observed": 7, "modeled": 7.2, "ci_low": 4, "ci_high": 11, "obs_id": "obs_2018_02"},
        ],
    )
    write_observation_provenance(
        app_dir / "output" / "observation_provenance.json",
        sources={
            "src_tbl": {
                "filename": "surveillance_train.csv",
                "title": "Bulletin Table 1",
                "source_url": "https://example.org/bulletin.pdf",
                "source_sha256": src_sha,
                "extraction_method": "pdfplumber_table",
                "elements": [
                    {"element_id": "cell_n", "label": "North Jan 2018", "locator": loc_north, "raw_value": 11},
                    {"element_id": "cell_s", "label": "South Jan 2018", "locator": loc_south, "raw_value": 2},
                ],
            },
            "src_hist": {
                "filename": "fig2_age_hist.png",
                "title": "Digitized Age Histogram",
                "media_type": "digitized_histogram",
                "extraction_method": "plot_digitizer",
                "histogram": {"bin_edges": [0, 5, 15, 50], "counts": [12, 34, 8]},
            },
        },
        observations=[
            {
                "obs_id": "obs_2018_01",
                "split": "train",
                "metric": "cases",
                "stratum": "all",
                "period": "2018-01",
                "value": 13,
                "units": "cases",
                "denominator": "total population",
                "transformation": {"op": "sum", "expression": "11 + 2 = 13"},
                "source_refs": [
                    {"source_id": "src_tbl", "element_id": "cell_n", "locator": loc_north, "raw_value": 11},
                    {"source_id": "src_tbl", "element_id": "cell_s", "locator": loc_south, "raw_value": 2},
                ],
            },
            {
                "obs_id": "obs_2018_02",
                "split": "train",
                "metric": "cases",
                "stratum": "all",
                "period": "2018-02",
                "value": 7,
                "units": "cases",
                "digitization_uncertainty": 0.5,
                "source_refs": [
                    {"source_id": "src_hist", "locator": {"figure_id": "Fig2", "panel": "B", "bin_edges": [0, 5, 15, 50]}, "raw_value": 7},
                ],
            },
        ],
    )

    payload = extract_workspace_payload(app_dir, log_dir=log_dir)
    prov = payload["observation_provenance"]
    assert prov["present"] is True
    assert prov["summary"]["n_fit_obs_verified"] == 2
    assert prov["summary"]["n_fit_obs_provenance_gap"] == 0
    assert prov["summary"]["n_stale_sources"] == 0

    # Forward link: observation 13 -> both table cells + sum transformation
    obs1 = prov["observations_by_id"]["obs_2018_01"]
    assert obs1["provenance_status"] == "verified"
    assert obs1["transformation"]["op"] == "sum"
    assert len(obs1["source_refs"]) == 2
    assert {r["raw_value"] for r in obs1["source_refs"]} == {11, 2}

    # Reverse link: source AND both cells point back to obs_2018_01
    src_tbl = prov["sources"]["src_tbl"]
    assert src_tbl["digest_status"] == "valid"
    assert any(d["obs_id"] == "obs_2018_01" and d["op"] == "sum" for d in src_tbl["derived_observations"])
    for el in src_tbl["elements"]:
        assert any(d["obs_id"] == "obs_2018_01" for d in el["derived_observations"])

    # Digitized histogram carries explicit reconstructed label
    obs2 = prov["observations_by_id"]["obs_2018_02"]
    assert obs2["is_reconstructed"] is True
    assert "Reconstructed" in obs2["reconstructed_label"]
    assert prov["sources"]["src_hist"]["is_reconstructed"] is True

    # Mutating underlying source file triggers live SHA-256 staleness invalidation
    src_csv.write_text("subregion,period,cases\nNorth,2018-01,99\nSouth,2018-01,2\n", encoding="utf-8")
    stale_prov = load_observation_provenance(
        app_dir, allow_holdout=True, fit_series=payload["fit_series"], diag_series={}
    )
    assert stale_prov["sources"]["src_tbl"]["digest_status"] == "stale_digest"
    assert stale_prov["observations_by_id"]["obs_2018_01"]["stale"] is True
    assert stale_prov["observations_by_id"]["obs_2018_01"]["provenance_status"] == "stale_digest"
    assert stale_prov["summary"]["n_stale_sources"] == 1
    assert stale_prov["summary"]["n_stale_observations"] == 1


def test_544_sealed_provenance_redaction_and_bundle_hygiene(tmp_path: Path):
    app_dir, log_dir = _make_sealed_app(tmp_path, "sealed_prov")
    train_src = app_dir / "data_collected" / "epi_train.csv"
    full_src = app_dir / "data_collected" / "epi_full.csv"
    hold_src = app_dir / "data_collected" / "holdout_targets.csv"
    train_src.write_text("year,cases\n2018,10\n", encoding="utf-8")
    full_src.write_text("year,cases\n2018,10\n2022,999\n", encoding="utf-8")
    hold_src.write_text("year,cases\n2022,999\n", encoding="utf-8")

    _write_csv(
        app_dir / "output" / "calibration_fit.csv",
        ["period", "stratum", "metric", "split", "observed", "modeled", "ci_low", "ci_high"],
        [
            {"period": "2018", "stratum": "all", "metric": "cases", "split": "train", "observed": 10, "modeled": 10.5, "ci_low": 8, "ci_high": 13},
            {"period": "2022", "stratum": "all", "metric": "cases", "split": "holdout", "observed": 999, "modeled": 500, "ci_low": 400, "ci_high": 600},
        ],
    )
    write_diagnostic_timeseries(
        app_dir / "output" / "calibration_diagnostics_timeseries.csv",
        [
            {"period": "2018-01", "stratum": "all", "metric": "cases", "split": "train", "observed": 10, "modeled": 10.5, "entered_objective": False},
            {"period": "2022-01", "stratum": "all", "metric": "cases", "split": "holdout", "observed": 999, "modeled": 500, "entered_objective": False},
        ],
    )
    write_observation_provenance(
        app_dir / "output" / "observation_provenance.json",
        sources={
            "s_train": {"filename": "epi_train.csv", "source_sha256": _sha256(train_src)},
            "s_full": {"filename": "epi_full.csv", "source_sha256": _sha256(full_src)},
            "s_hold": {"filename": "holdout_targets.csv", "source_sha256": _sha256(hold_src)},
        },
        observations=[
            {"obs_id": "o_tr", "split": "train", "metric": "cases", "stratum": "all", "period": "2018", "value": 10, "source_refs": [{"source_id": "s_train", "locator": {"row_index": 0}}]},
            {"obs_id": "o_full_leak", "split": "train", "metric": "cases", "stratum": "all", "period": "2018", "value": 10, "source_refs": [{"source_id": "s_full", "locator": {"row_index": 0}}]},
            {"obs_id": "o_ho", "split": "holdout", "metric": "cases", "stratum": "all", "period": "2022", "value": 999, "source_refs": [{"source_id": "s_hold", "locator": {"row_index": 0}}]},
        ],
    )

    payload = extract_workspace_payload(app_dir, log_dir=log_dir)
    prov = payload["observation_provenance"]
    assert list(prov["sources"].keys()) == ["s_train"]
    assert list(prov["observations_by_id"].keys()) == ["o_tr"]
    assert prov["summary"]["redacted_while_sealed"] >= 4
    assert "diag|holdout|cases|all" not in payload["diagnostic_timeseries"]["series"]
    assert "999" not in json.dumps(payload)

    # Bundle packing while sealed must also filter diagnostic CSV and redact provenance JSON
    bundle_zip = tmp_path / "sealed_bundle.zip"
    pack_run_bundle(bundle_zip, app_dir=app_dir, log_dir=log_dir)
    with zipfile.ZipFile(bundle_zip, "r") as zf:
        diag_names = [n for n in zf.namelist() if n.endswith("calibration_diagnostics_timeseries.csv")]
        prov_names = [n for n in zf.namelist() if n.endswith("observation_provenance.json")]
        assert diag_names and prov_names
        diag_text = zf.read(diag_names[0]).decode("utf-8")
        assert "holdout" not in diag_text and "999" not in diag_text
        prov_text = zf.read(prov_names[0]).decode("utf-8")
        assert "o_ho" not in prov_text and "holdout_targets" not in prov_text and "999" not in prov_text
        assert "o_tr" in prov_text


# ---------------------------------------------------------------------------
# Issue #545: Per-hypothesis join (explicit model col, companion prefix, keys)
# ---------------------------------------------------------------------------


def test_545_companion_model_column_prefix_cis_order_invariance_and_conflicts(tmp_path: Path):
    app_dir_a, log_dir_a = _make_unlocked_app(tmp_path, "hyp_a")
    app_dir_b, log_dir_b = _make_unlocked_app(tmp_path, "hyp_b")

    main_rows = [
        {"period": "2018", "stratum": "all", "metric": "cases", "split": "train", "observed": 100, "modeled": 98, "ci_low": 80, "ci_high": 120},
        {"period": "2019", "stratum": "all", "metric": "cases", "split": "train", "observed": 120, "modeled": 118, "ci_low": 95, "ci_high": 145},
        # Two rolling-origin forecasts for the SAME target period 2020 from different origins/horizons
        {"period": "2020", "origin_period": "2018", "horizon": "2", "stratum": "all", "metric": "cases", "split": "rolling_origin", "observed": 130, "modeled": 125, "ci_low": 90, "ci_high": 160},
        {"period": "2020", "origin_period": "2019", "horizon": "1", "stratum": "all", "metric": "cases", "split": "rolling_origin", "observed": 130, "modeled": 129, "ci_low": 105, "ci_high": 152},
    ]
    comp_rows = [
        {"period": "2018", "stratum": "all", "metric": "by_hypothesis_cases", "split": "train", "model": "H1", "observed": 100, "modeled": 92, "ci_low": 75, "ci_high": 110},
        {"period": "2018", "stratum": "all", "metric": "by_hypothesis_cases", "split": "train", "model": "H2", "observed": 100, "modeled": 106, "ci_low": 85, "ci_high": 128},
        {"period": "2018", "stratum": "all", "metric": "by_hypothesis_cases", "split": "train", "model": "H3", "observed": 100, "modeled": 99, "ci_low": 82, "ci_high": 118},
        # Intentional observed mismatch & missing model ID (must warn, NEVER overwrite primary obs or stacked!)
        {"period": "2019", "stratum": "all", "metric": "cases", "split": "train", "model": "H1", "observed": 999, "modeled": 110, "ci_low": 88, "ci_high": 132},
        {"period": "2019", "stratum": "all", "metric": "cases", "split": "train", "model": "", "observed": 120, "modeled": 777, "ci_low": 700, "ci_high": 800},
        {"period": "2020", "origin_period": "2018", "horizon": "2", "stratum": "all", "metric": "cases", "split": "rolling_origin", "model": "H1", "observed": 130, "modeled": 121, "ci_low": 85, "ci_high": 155},
        {"period": "2020", "origin_period": "2019", "horizon": "1", "stratum": "all", "metric": "cases", "split": "rolling_origin", "model": "H1", "observed": 130, "modeled": 128, "ci_low": 100, "ci_high": 150},
    ]

    for app_d, c_rows in ((app_dir_a, comp_rows), (app_dir_b, list(reversed(comp_rows)))):
        _write_csv(
            app_d / "output" / "calibration_fit.csv",
            ["period", "origin_period", "horizon", "stratum", "metric", "split", "observed", "modeled", "ci_low", "ci_high"],
            main_rows,
        )
        _write_csv(
            app_d / "output" / "calibration_fit_by_hypothesis.csv",
            ["period", "origin_period", "horizon", "stratum", "metric", "split", "model", "observed", "modeled", "ci_low", "ci_high"],
            c_rows,
        )

    pa = extract_workspace_payload(app_dir_a, log_dir=log_dir_a)
    pb = extract_workspace_payload(app_dir_b, log_dir=log_dir_b)

    # Metric prefix `by_hypothesis_` stripped and joined into `train|cases|all` (no orphan duplicate stream!)
    assert "train|cases|all" in pa["fit_series"]
    assert "train|by_hypothesis_cases|all" not in pa["fit_series"]

    ser_a = pa["fit_series"]["train|cases|all"]
    ser_b = pb["fit_series"]["train|cases|all"]
    assert len(ser_a["points"]) == 2
    p2018 = ser_a["points"][0]
    assert p2018["stacked"] == 98.0
    assert p2018["h1"] == 92.0 and p2018["h1_ci_low"] == 75.0 and p2018["h1_ci_high"] == 110.0
    assert p2018["h2"] == 106.0 and p2018["h2_ci_low"] == 85.0 and p2018["h2_ci_high"] == 128.0
    assert p2018["hypotheses"]["h3"]["modeled"] == 99.0

    # Primary obs & stacked preserved on conflict / ambiguity + explicit warnings surfaced
    p2019 = ser_a["points"][1]
    assert p2019["obs"] == 120.0
    assert p2019["stacked"] == 118.0
    assert p2019.get("ambiguous_model_id") is True
    assert len(p2019.get("obs_conflicts", [])) == 1
    assert any("conflicting observed value" in w for w in ser_a.get("join_warnings", []))
    assert any("ambiguous model ID" in w for w in ser_a.get("join_warnings", []))

    # Order-invariance across shuffled companion CSV rows
    assert ser_a["points"][0]["h1"] == ser_b["points"][0]["h1"]
    assert ser_a["points"][0]["h2"] == ser_b["points"][0]["h2"]
    assert pa["fit_summary"][0]["wape_h1"] == pb["fit_summary"][0]["wape_h1"]
    assert pa["fit_summary"][0]["wape_h2"] == pb["fit_summary"][0]["wape_h2"]

    # Rolling-origin forecasts with same period but distinct origin/horizon remain distinct!
    ro_pts = pa["fit_series"]["rolling_origin|cases|all"]["points"]
    assert len(ro_pts) == 2
    by_orig = {p["origin"]: p for p in ro_pts}
    assert by_orig["2018"]["stacked"] == 125.0 and by_orig["2018"]["h1"] == 121.0
    assert by_orig["2019"]["stacked"] == 129.0 and by_orig["2019"]["h1"] == 128.0


# ---------------------------------------------------------------------------
# Issue #546: Unit-safe, overlap-free WAPE & calibration gates
# ---------------------------------------------------------------------------


def test_546_mixed_units_encoding_invariance_overlap_and_zero_denom():
    # Stream 1: cases ~ 10,000 (nearly exact fit, WAPE = 0.01)
    # Stream 2: coverage (bad fit: obs=0.80, mod=0.20 -> WAPE = 0.75)
    rows_frac = [
        {"split": "train", "metric": "cases", "stratum": "all", "period": "2018-01", "observed": 10000.0, "modeled": 9900.0, "units": "cases"},
        {"split": "train", "metric": "cases", "stratum": "all", "period": "2018-02", "observed": 10000.0, "modeled": 10100.0, "units": "cases"},
        {"split": "train", "metric": "coverage", "stratum": "all", "period": "2018-01", "observed": 0.80, "modeled": 0.20, "units": "proportion"},
        {"split": "train", "metric": "coverage", "stratum": "all", "period": "2018-02", "observed": 0.80, "modeled": 0.20, "units": "proportion"},
    ]
    rows_pct = [
        dict(r, observed=r["observed"] * 100.0, modeled=r["modeled"] * 100.0, units="percent")
        if r["metric"] == "coverage"
        else dict(r)
        for r in rows_frac
    ]

    res_frac = compute_group_aware_wape(rows_frac)
    res_pct = compute_group_aware_wape(rows_pct)

    # Naive raw pooled WAPE would be ~0.01 (completely hiding the 0.75 coverage failure!)
    assert res_frac["raw_pooled_wape"] < 0.02
    # Group-aware WAPE averages equal weight across unit groups: (0.01 + 0.75) / 2 = 0.38
    assert res_frac["overall_wape"] == pytest.approx(0.38, abs=1e-4)
    assert res_frac["overall_wape"] == pytest.approx(res_pct["overall_wape"], abs=1e-4)
    assert res_frac["gate_wape"] == pytest.approx(res_pct["gate_wape"], abs=1e-4)
    assert res_frac["aggregation_rule"] == "equal_group_mean"

    # Overlapping annual summary over monthly counts is automatically excluded!
    rows_overlap = rows_frac[:2] + [
        {"split": "train", "metric": "annual_cases", "stratum": "all", "period": "2018", "observed": 20000.0, "modeled": 20000.0, "units": "cases"},
    ]
    res_ov = compute_group_aware_wape(rows_overlap)
    assert res_ov["n_scored_rows"] == 2
    assert res_ov["n_excluded_rows"] == 1
    assert any(e["reason"] == "overlapping_annual_summary_over_finer_cadence" for e in res_ov["excluded_streams"])
    assert res_ov["overall_wape"] == pytest.approx(0.01, abs=1e-4)

    # Zero-denominator group handled explicitly without ZeroDivisionError
    rows_zero = [
        {"split": "train", "metric": "deaths", "stratum": "all", "period": "2018", "observed": 0.0, "modeled": 2.0, "units": "deaths"},
    ]
    res_z = compute_group_aware_wape(rows_zero)
    assert res_z["overall_wape"] is None
    assert res_z["groups"]["count:deaths"]["zero_denominator"] is True
    assert any("zero observed denominator" in w for w in res_z["comparability_warnings"])

    # Legacy unknown units fail closed: gate_wape >= max(overall_wape, raw_pooled_wape)
    rows_unknown = [
        {"split": "train", "metric": "alpha_signal", "stratum": "all", "period": "2018", "observed": 100.0, "modeled": 90.0},
        {"split": "train", "metric": "beta_signal", "stratum": "all", "period": "2018", "observed": 1.0, "modeled": 0.2},
    ]
    res_unk = compute_group_aware_wape(rows_unknown)
    assert res_unk["has_unknown_comparability"] is True
    assert any("unknown unit comparability" in w for w in res_unk["comparability_warnings"])
    assert res_unk["gate_wape"] >= res_unk["overall_wape"]


def test_546_verifier_and_dashboard_agree_and_gate_mixed_units(tmp_path: Path):
    app_dir, log_dir = _make_unlocked_app(tmp_path, "wape_gate")
    _write_csv(
        app_dir / "output" / "calibration_fit.csv",
        ["period", "stratum", "metric", "split", "observed", "modeled", "ci_low", "ci_high", "units"],
        [
            {"period": "2018", "stratum": "all", "metric": "cases", "split": "train", "observed": 10000, "modeled": 9900, "ci_low": 9000, "ci_high": 11000, "units": "cases"},
            {"period": "2019", "stratum": "all", "metric": "cases", "split": "train", "observed": 10000, "modeled": 10100, "ci_low": 9000, "ci_high": 11000, "units": "cases"},
            {"period": "2018", "stratum": "all", "metric": "coverage", "split": "train", "observed": 0.40, "modeled": 1.00, "ci_low": 0.80, "ci_high": 1.00, "units": "proportion"},
            {"period": "2019", "stratum": "all", "metric": "coverage", "split": "train", "observed": 0.40, "modeled": 1.00, "ci_low": 0.80, "ci_high": 1.00, "units": "proportion"},
        ],
    )
    cal = {"ess": 400, "rhat_max": 1.01, "fitted_parameters": {"H1": {"p1": 0.5}}}
    (app_dir / "output" / "calibration.json").write_text(json.dumps(cal), encoding="utf-8")

    hard: list[str] = []
    warn: list[str] = []
    metrics: dict = {}
    check_calibration_and_holdout(
        app_dir, hard, warn, metrics,
        stage="calibration", is_deep=True,
    )
    # Group-aware WAPE = (0.01 + 1.50) / 2 = 0.755 > 0.65 -> trips pooled train WAPE gate!
    assert metrics["train_wape"] == pytest.approx(0.755, abs=1e-3)
    assert metrics["train_wape_aggregation_rule"] == "equal_group_mean"
    assert any("train" in h.lower() and "wape" in h.lower() for h in hard)

    # Dashboard computes the exact same group-aware WAPE
    payload = extract_workspace_payload(app_dir, log_dir=log_dir)
    assert payload["wape_scoring_audit"]["train"]["overall_wape"] == pytest.approx(metrics["train_wape"], abs=1e-4)
    assert set(payload["wape_scoring_audit"]["train"]["groups"].keys()) == set(metrics["train_wape_by_group"].keys())


# ---------------------------------------------------------------------------
# v4.5.3 Post-Merge Verifier Edge Cases + HTML/JS Rendering + Version Sync
# ---------------------------------------------------------------------------


def test_v453_verifier_edge_cases_hardened(tmp_path: Path):
    # 1. `_is_superseded_hist_key` protects core prod blocks even with `superseded_` prefix,
    #    while still recognizing non-core superseded attempt containers
    assert _is_superseded_hist_key("superseded_hypotheses") is False
    assert _is_superseded_hist_key("superseded_sampler") is False
    assert _is_superseded_hist_key("superseded_attempt_1") is True
    assert _is_superseded_hist_key("failed_attempts") is True

    # 2. Expanded wall-clock stop regex + non-canonical `Hypotheses` key in posterior_diagnostics.json
    app_dir, log_dir = _make_unlocked_app(tmp_path, "edge_cases")
    _write_csv(
        app_dir / "output" / "calibration_fit.csv",
        ["period", "stratum", "metric", "split", "observed", "modeled", "ci_low", "ci_high"],
        [
            {"period": "2018", "stratum": "all", "metric": "cases", "split": "train", "observed": 100, "modeled": 98, "ci_low": 80, "ci_high": 120},
            {"period": "2019", "stratum": "all", "metric": "cases", "split": "train", "observed": 110, "modeled": 108, "ci_low": 85, "ci_high": 130},
        ],
    )
    cal = {
        "ess": 400,
        "rhat_max": 1.01,
        "hypotheses": {
            "H1": {"ess": 400, "rhat_max": 1.01, "stopped_reason": "hit max_wall_clock deadline"},
        },
        "fitted_parameters": {"H1": {"p1": 0.5}},
    }
    (app_dir / "output" / "calibration.json").write_text(json.dumps(cal), encoding="utf-8")
    (app_dir / "output" / "posterior_diagnostics.json").write_text(
        json.dumps({"Hypotheses": {"H1": {"ess": 400, "rhat_max": 1.01}}}),
        encoding="utf-8",
    )
    hard: list[str] = []
    warn: list[str] = []
    metrics: dict = {}
    check_calibration_and_holdout(
        app_dir, hard, warn, metrics,
        stage="calibration", is_deep=True,
    )
    assert any("wall" in h.lower() or "deadline" in h.lower() or "stopped" in h.lower() for h in hard)
    assert any("posterior_diagnostics" in h.lower() or "non-canonical" in h.lower() for h in hard)


def test_v454_dashboard_html_renders_and_js_passes_node_syntax_check(tmp_path: Path):
    app_dir, log_dir = _make_unlocked_app(tmp_path, "html_run")
    _write_csv(
        app_dir / "output" / "calibration_fit.csv",
        ["period", "stratum", "metric", "split", "observed", "modeled", "ci_low", "ci_high", "units"],
        [{"period": "2018-01", "stratum": "all", "metric": "cases", "split": "train", "observed": 12, "modeled": 11, "ci_low": 8, "ci_high": 15, "units": "cases"}],
    )
    payload = extract_workspace_payload(app_dir, log_dir=log_dir)
    html = render_html_string({"generated_at": "2026-12-17", "runs": [payload]})
    assert "Observation Provenance Inspector" in html
    assert "Unit-Safe WAPE Scoring Contract" in html
    assert "Shared calendar axis" in html
    assert "Reconstructed from digitized source data" in html

    node_bin = shutil.which("node")
    if node_bin:
        m = re.search(r"<script>(.*)</script>", html, re.S)
        assert m is not None
        js_file = tmp_path / "dash_check.js"
        js_file.write_text(m.group(1), encoding="utf-8")
        res = subprocess.run([node_bin, "--check", str(js_file)], capture_output=True, text=True)
        assert res.returncode == 0, res.stderr


def test_v454_version_sync():
    ver_t = tuple(int(x) for x in __version__.split(".")[:3])
    assert ver_t >= (4, 5, 4)
    root = Path(__file__).resolve().parents[1]
    pjson = json.loads((root / "cowork-plugin" / ".claude-plugin" / "plugin.json").read_text(encoding="utf-8"))
    assert pjson["version"] == __version__
    assert f"v{__version__}" in (root / "README.md").read_text(encoding="utf-8")
    assert f"v{__version__}" in (root / "cowork-plugin" / "README.md").read_text(encoding="utf-8")
    assert f"v{__version__}" in (root / "cowork-plugin" / "skills" / "policy-modeling" / "SKILL.md").read_text(encoding="utf-8")
