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

    # Writing separate Stage-2b holdout_fit.csv / holdout_eval.json preserves the exact pre-holdout digest
    (app_dir / "output" / "holdout_fit.csv").write_text(
        "period,stratum,metric,split,observed,modeled,ci_low,ci_high\n2020-01,all,cases,holdout,14,13,9,18\n",
        encoding="utf-8",
    )
    (app_dir / "output" / "holdout_eval.json").write_text(json.dumps({"wape": 0.07}), encoding="utf-8")
    assert calibration_state_digest(app_dir) == pre_dig

    # Mutating a pre-holdout diagnostic row trips digest verification
    tampered_train = dict(train_row, modeled=99)
    write_diagnostic_timeseries(diag_p, [tampered_train])
    assert calibration_state_digest(app_dir) != pre_dig

    # Restore diagnostic CSV and mutate stream_metadata.json -> trips digest verification
    write_diagnostic_timeseries(diag_p, [train_row])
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
    hist_png = app_dir / "data_collected" / "fig2_age_hist.png"
    hist_png.write_bytes(b"\x89PNG\r\n\x1a\nFAKE_HISTOGRAM_BYTES")
    hist_sha = _sha256(hist_png)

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
                "source_sha256": hist_sha,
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
    full_src.write_text("year,cases\n2018,10\n2022,987654\n", encoding="utf-8")
    hold_src.write_text("year,cases\n2022,987654\n", encoding="utf-8")

    _write_csv(
        app_dir / "output" / "calibration_fit.csv",
        ["period", "stratum", "metric", "split", "observed", "modeled", "ci_low", "ci_high"],
        [
            {"period": "2018", "stratum": "all", "metric": "cases", "split": "train", "observed": 10, "modeled": 10.5, "ci_low": 8, "ci_high": 13},
            {"period": "2022", "stratum": "all", "metric": "cases", "split": "holdout", "observed": 987654, "modeled": 500, "ci_low": 400, "ci_high": 600},
        ],
    )
    write_diagnostic_timeseries(
        app_dir / "output" / "calibration_diagnostics_timeseries.csv",
        [
            {"period": "2018-01", "stratum": "all", "metric": "cases", "split": "train", "observed": 10, "modeled": 10.5, "entered_objective": False},
            {"period": "2022-01", "stratum": "all", "metric": "cases", "split": "holdout", "observed": 987654, "modeled": 500, "entered_objective": False},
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
            {"obs_id": "o_ho", "split": "holdout", "metric": "cases", "stratum": "all", "period": "2022", "value": 987654, "source_refs": [{"source_id": "s_hold", "locator": {"row_index": 0}}]},
        ],
    )

    payload = extract_workspace_payload(app_dir, log_dir=log_dir)
    prov = payload["observation_provenance"]
    assert list(prov["sources"].keys()) == ["s_train"]
    assert list(prov["observations_by_id"].keys()) == ["o_tr"]
    assert prov["summary"]["redacted_while_sealed"] >= 4
    assert "diag|holdout|cases|all" not in payload["diagnostic_timeseries"]["series"]
    assert "987654" not in json.dumps(payload)

    # Bundle packing while sealed must filter EVERY member — zero withheld rows anywhere in the ZIP!
    bundle_zip = tmp_path / "sealed_bundle.zip"
    pack_run_bundle(bundle_zip, app_dir=app_dir, log_dir=log_dir)
    with zipfile.ZipFile(bundle_zip, "r") as zf:
        for member in zf.namelist():
            raw = zf.read(member).decode("utf-8", errors="ignore")
            assert "987654" not in raw, f"Withheld sentinel '987654' leaked in ZIP member {member}"
            assert "holdout_targets" not in raw, f"Withheld file name leaked in ZIP member {member}"
            assert not member.endswith("epi_full.csv"), f"Unsplit CSV leaked in sealed ZIP: {member}"
        diag_names = [n for n in zf.namelist() if n.endswith("calibration_diagnostics_timeseries.csv")]
        prov_names = [n for n in zf.namelist() if n.endswith("observation_provenance.json")]
        assert diag_names and prov_names
        diag_text = zf.read(diag_names[0]).decode("utf-8")
        assert "holdout" not in diag_text
        prov_text = zf.read(prov_names[0]).decode("utf-8")
        assert "o_ho" not in prov_text and "o_tr" in prov_text

        # Round-trip extracted sealed bundle: valid train SHA-256 stays valid (LF preserved!)
        ext_dir = tmp_path / "extracted_sealed"
        zf.extractall(ext_dir)
        ext_app = next(ext_dir.rglob("observation_provenance.json")).parents[1]
        rt_prov = load_observation_provenance(ext_app, allow_holdout=False)
        assert rt_prov["sources"]["s_train"]["digest_status"] == "valid"
        assert rt_prov["observations_by_id"]["o_tr"]["provenance_status"] == "verified"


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
    assert any("wall" in w.lower() or "deadline" in w.lower() or "stopped" in w.lower() for w in warn), warn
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


# ---------------------------------------------------------------------------
# PR #549 Adversarial Review Hardening Regressions (Codex + Copilot + Claude)
# ---------------------------------------------------------------------------


def test_pr549_p0_freeze_covers_all_scoring_and_diagnostic_fields(tmp_path: Path):
    app_dir, _ = _make_unlocked_app(tmp_path, "freeze_scoring")
    (app_dir / "output" / "calibration.json").write_text(json.dumps({"ess": 500}), encoding="utf-8")
    fit_p = app_dir / "output" / "calibration_fit.csv"
    base_rows = [
        {"period": "2018", "stratum": "all", "metric": "coverage", "split": "train", "observed": 0.4, "modeled": 1.0, "ci_low": 0.8, "ci_high": 1.0, "units": "proportion", "scoring_role": "fitted_target"},
        {"period": "2019", "stratum": "all", "metric": "coverage", "split": "train", "observed": 0.4, "modeled": 1.0, "ci_low": 0.8, "ci_high": 1.0, "units": "proportion", "scoring_role": "fitted_target"},
    ]
    _write_csv(fit_p, list(base_rows[0].keys()), base_rows)
    dig0 = calibration_state_digest(app_dir)

    # Writing separate Stage-2b holdout_fit.csv after unlock preserves the exact pre-holdout digest!
    (app_dir / "output" / "holdout_fit.csv").write_text(
        "period,stratum,metric,split,observed,modeled,entered_objective\n2022-01,all,cases,holdout,50,48,false\n",
        encoding="utf-8",
    )
    assert calibration_state_digest(app_dir) == dig0

    # Mutating `scoring_role` post-unlock MUST change digest (blocks P0 #1 bypass)
    tampered = [dict(r, scoring_role="diagnostic_only") for r in base_rows]
    _write_csv(fit_p, list(tampered[0].keys()), tampered)
    assert calibration_state_digest(app_dir) != dig0

    # Restore fit CSV and check pre-holdout diagnostic field sensitivity (ci_high, date_end, h1)
    _write_csv(fit_p, list(base_rows[0].keys()), base_rows)
    diag_p = app_dir / "output" / "calibration_diagnostics_timeseries.csv"
    diag_row = {
        "period": "2018-01", "date_start": "2018-01-01", "date_end": "2018-01-31",
        "stratum": "all", "metric": "cases", "split": "train",
        "observed": 5, "modeled": 6, "ci_low": 4, "ci_high": 7, "h1": 7, "entered_objective": False,
    }
    write_diagnostic_timeseries(diag_p, [diag_row])
    dig_diag = calibration_state_digest(app_dir)
    for field, new_v in (("ci_high", 20), ("date_end", "2018-06-30"), ("h1", 8)):
        write_diagnostic_timeseries(diag_p, [dict(diag_row, **{field: new_v})])
        assert calibration_state_digest(app_dir) != dig_diag


def test_pr549_p0_sealed_provenance_graph_and_stream_metadata_redaction(tmp_path: Path):
    app_dir, log_dir = _make_sealed_app(tmp_path, "sealed_graph")
    bull = app_dir / "data_collected" / "bulletin.pdf"
    bull.write_bytes(b"%PDF-1.4 bulletin bytes")
    fig = app_dir / "data_collected" / "fig.png"
    fig.write_bytes(b"\x89PNG\r\n\x1a\nfig bytes")

    _write_csv(
        app_dir / "output" / "calibration_fit.csv",
        ["period", "stratum", "metric", "split", "observed", "modeled", "ci_low", "ci_high"],
        [{"period": "2018", "stratum": "all", "metric": "cases", "split": "train", "observed": 10, "modeled": 10, "ci_low": 8, "ci_high": 12}],
    )
    (app_dir / "output" / "stream_metadata.json").write_text(
        json.dumps({"streams": {
            "train|cases|all": {"split": "train", "units": "cases"},
            "holdout|cases|all": {"split": "holdout", "observed": 8346721},
        }}),
        encoding="utf-8",
    )
    write_observation_provenance(
        app_dir / "output" / "observation_provenance.json",
        sources={
            "s_bull": {
                "filename": "bulletin.pdf",
                "source_sha256": _sha256(bull),
                "elements": [
                    {
                        "element_id": "el_tr",
                        "split": "train",
                        "raw_value": 10,
                        # Caller-injected holdout reverse link must be reset!
                        "derived_observations": [{"split": "holdout", "value": 777111}],
                    },
                    {"element_id": "el_ho_only", "raw_value": 666222},
                    {"element_id": "el_ho_marked", "split": "holdout", "raw_value": 555333},
                    {"element_id": "el_null_rev", "split": "train", "raw_value": 10, "derived_observations": None},
                ],
            },
            "s_fig_ho": {
                "filename": "fig.png",
                "source_sha256": _sha256(fig),
                "split": "holdout",
                "histogram": {"bin_edges": [0, 10], "counts": [444888]},
            },
            "s_fig_mixed": {
                "filename": "fig.png",
                "source_sha256": _sha256(fig),
                "elements": [{"element_id": "f_ho", "split": "holdout", "raw_value": 333999}],
                "histogram": {"bin_edges": [0, 10], "counts": [222999]},
            },
        },
        observations=[
            # Permitted train obs with stale ref digest to verify round-trip preservation
            {"obs_id": "o_ok", "split": "train", "metric": "cases", "stratum": "all", "period": "2018", "value": 10, "source_refs": [{"source_id": "s_bull", "element_id": "el_tr", "locator": {"page": 1}, "source_sha256": "0" * 64}]},
            # Pipe-delimited holdout fit_key without separate split
            {"obs_id": "o_pipe_ho", "fit_key": "holdout|cases|all|2023", "value": 111888, "source_refs": []},
            # Blank split obs (fail-closed while sealed!)
            {"obs_id": "o_blank", "metric": "cases", "period": "2023", "value": 999444, "source_refs": []},
            # Holdout obs referencing el_ho_only -> el_ho_only must be pruned from s_bull.elements!
            {"obs_id": "o_ho_el", "split": "holdout", "metric": "cases", "period": "2023", "value": 666222, "source_refs": [{"source_id": "s_bull", "element_id": "el_ho_only", "locator": {"page": 2}}]},
            # Train obs referencing redacted holdout element -> must be redacted!
            {"obs_id": "o_tr_ref_ho_el", "split": "train", "metric": "cases", "period": "2018", "value": 555333, "source_refs": [{"source_id": "s_bull", "element_id": "el_ho_marked", "raw_value": 555333, "locator": {"page": 3}}]},
        ],
    )

    payload = extract_workspace_payload(app_dir, log_dir=log_dir)
    dump = json.dumps(payload)
    for sentinel in ("8346721", "777111", "666222", "555333", "444888", "333999", "222999", "111888", "999444"):
        assert sentinel not in dump, f"Withheld sentinel {sentinel} leaked into sealed payload!"
    assert "o_ok" in payload["observation_provenance"]["observations_by_id"]
    # Reference-level wrong SHA-256 stays stale (NOT flipped to verified)
    assert payload["observation_provenance"]["observations_by_id"]["o_ok"]["stale"] is True

    bundle_zip = tmp_path / "sealed_graph.zip"
    pack_run_bundle(bundle_zip, app_dir=app_dir, log_dir=log_dir)
    with zipfile.ZipFile(bundle_zip, "r") as zf:
        for member in zf.namelist():
            raw = zf.read(member).decode("utf-8", errors="ignore")
            for sentinel in ("8346721", "777111", "666222", "555333", "444888", "333999", "222999", "111888", "999444"):
                assert sentinel not in raw, f"Withheld sentinel {sentinel} leaked in ZIP member {member}"
        ext = tmp_path / "ext_graph"
        zf.extractall(ext)
        ext_app = next(ext.rglob("observation_provenance.json")).parents[1]
        rt = load_observation_provenance(ext_app, allow_holdout=False)
        assert rt["observations_by_id"]["o_ok"]["stale"] is True


def test_pr549_p1_wape_proportion_invariance_overlap_weights_and_edge_cases(tmp_path: Path):
    # 1. Two proportion streams: encoding one as percent vs fraction gives IDENTICAL overall & gate WAPE
    rows_both_frac = [
        {"split": "train", "metric": "coverage", "stratum": "all", "period": "2018", "observed": 0.8, "modeled": 0.8, "units": "fraction"},
        {"split": "train", "metric": "prevalence", "stratum": "all", "period": "2018", "observed": 0.1, "modeled": 0.24, "units": "fraction"},
    ]
    rows_mixed_enc = [
        rows_both_frac[0],
        {"split": "train", "metric": "prevalence", "stratum": "all", "period": "2018", "observed": 10.0, "modeled": 24.0, "units": "percent"},
    ]
    w_ff = compute_group_aware_wape(rows_both_frac)
    w_fp = compute_group_aware_wape(rows_mixed_enc)
    assert w_ff["overall_wape"] == pytest.approx(0.14 / 0.90, abs=1e-4)
    assert w_fp["overall_wape"] == pytest.approx(w_ff["overall_wape"], abs=1e-4)
    assert w_fp["gate_wape"] == pytest.approx(w_ff["gate_wape"], abs=1e-4)

    # 2. Compound rate token `cases_per_million` classifies as rate, NOT count:cases
    gk, _, _ = classify_stream_unit_group("cases_per_million")
    assert gk.startswith("rate:")

    # 3. Missing or entered_objective=false monthly rows do NOT erase scored annual target
    rows_missing_m = [
        {"split": "train", "metric": "cases", "stratum": "all", "period": "2020", "observed": 100.0, "modeled": 200.0},
        {"split": "train", "metric": "monthly_cases", "stratum": "all", "period": "2020-01", "observed": "", "modeled": 10.0},
        {"split": "train", "metric": "monthly_cases", "stratum": "all", "period": "2020-02", "observed": "", "modeled": 12.0},
    ]
    wm = compute_group_aware_wape(rows_missing_m)
    assert wm["n_scored_rows"] == 1 and wm["overall_wape"] == pytest.approx(1.0, abs=1e-4)

    rows_diag_m = [
        {"split": "train", "metric": "cases", "stratum": "all", "period": "2020", "observed": 100.0, "modeled": 200.0},
        {"split": "train", "metric": "monthly_cases", "stratum": "all", "period": "2020-01", "observed": 10.0, "modeled": 10.0, "entered_objective": False},
        {"split": "train", "metric": "monthly_cases", "stratum": "all", "period": "2020-02", "observed": 12.0, "modeled": 12.0, "entered_objective": False},
    ]
    wd = compute_group_aware_wape(rows_diag_m)
    assert wd["n_scored_rows"] == 1 and wd["overall_wape"] == pytest.approx(1.0, abs=1e-4)

    # 4. entered_objective=false on rolling_origin does NOT disable rolling scoring!
    ro_rows = [
        {"split": "rolling_origin", "metric": "cases", "stratum": "all", "period": f"202{i}", "observed": 100.0, "modeled": 200.0, "entered_objective": False}
        for i in range(4)
    ]
    wro = compute_group_aware_wape(ro_rows)
    assert wro["n_scored_rows"] == 4 and wro["overall_wape"] == pytest.approx(1.0, abs=1e-4)

    # 5. Incomplete group_weights falls back to equal_group_mean + emits warning (never discards failed group!)
    w_inc = compute_group_aware_wape(
        [
            {"split": "train", "metric": "cases", "stratum": "all", "period": "2020", "observed": 100.0, "modeled": 100.0, "units": "cases"},
            {"split": "train", "metric": "deaths", "stratum": "all", "period": "2020", "observed": 10.0, "modeled": 25.0, "units": "deaths"},
        ],
        scoring_contract={"aggregation_rule": "weighted_group_mean", "group_weights": {"count:cases": 1.0}},
    )
    assert w_inc["overall_wape"] == pytest.approx(0.75, abs=1e-4)
    assert any("incomplete group_weights" in w for w in w_inc["comparability_warnings"])

    # 6. Claude #3: legacy untyped cases (WAPE=0.80) + deaths (WAPE=0.00) fails closed on gate_wape >= 0.79
    w_leg_cnt = compute_group_aware_wape([
        {"split": "train", "metric": "cases", "stratum": "all", "period": "2020", "observed": 1000.0, "modeled": 200.0},
        {"split": "train", "metric": "deaths", "stratum": "all", "period": "2020", "observed": 10.0, "modeled": 10.0},
    ])
    assert w_leg_cnt["gate_wape"] >= 0.79

    # 7. Truncated stream_metadata.json fails verifier hard + excluded derived summary doesn't trip per-stream gate
    app_dir, log_dir = _make_unlocked_app(tmp_path, "meta_err")
    _write_csv(
        app_dir / "output" / "calibration_fit.csv",
        ["period", "stratum", "metric", "split", "observed", "modeled", "ci_low", "ci_high", "scoring_role"],
        [
            {"period": "2018", "stratum": "all", "metric": "cases", "split": "train", "observed": 100, "modeled": 100, "ci_low": 90, "ci_high": 110, "scoring_role": "fitted_target"},
            *[{"period": str(2010 + i), "stratum": "all", "metric": "annual_cases", "split": "train", "observed": 100, "modeled": 210, "ci_low": 90, "ci_high": 250, "scoring_role": "derived_summary"} for i in range(8)],
        ],
    )
    (app_dir / "output" / "calibration.json").write_text(json.dumps({"ess": 400, "rhat_max": 1.01}), encoding="utf-8")
    (app_dir / "output" / "stream_metadata.json").write_text('{"streams":', encoding="utf-8")
    h, w, m = [], [], {}
    check_calibration_and_holdout(app_dir, h, w, m, stage="cal", is_deep=True)
    assert any("malformed output/stream_metadata.json" in x for x in h)
    # Excluded 8-period derived_summary must NOT trigger hard per-stream train WAPE failure!
    assert not any("annual_cases" in x for x in h)


def test_pr549_p1_rolling_unit_invariance_and_verifier_dashboard_parity(tmp_path: Path):
    # Rolling gate decision must be identical whether coverage is encoded as fraction or percent
    verdicts = []
    for cov_obs, cov_mod, cov_u in ((0.5, 0.95, "proportion"), (50.0, 95.0, "percent")):
        app_dir, _ = _make_unlocked_app(tmp_path, f"ro_{cov_u}")
        _write_csv(
            app_dir / "output" / "calibration_fit.csv",
            ["period", "stratum", "metric", "split", "observed", "modeled", "ci_low", "ci_high", "units"],
            [
                {"period": "2018", "stratum": "all", "metric": "cases", "split": "train", "observed": 100, "modeled": 100, "ci_low": 90, "ci_high": 110, "units": "cases"},
                {"period": "2019", "stratum": "all", "metric": "cases", "split": "rolling_origin", "observed": 100, "modeled": 190, "ci_low": 80, "ci_high": 220, "units": "cases"},
                {"period": "2019", "stratum": "all", "metric": "coverage", "split": "rolling_origin", "observed": cov_obs, "modeled": cov_mod, "ci_low": cov_obs * 0.5, "ci_high": cov_mod * 1.2, "units": cov_u},
                {"period": "2020", "stratum": "all", "metric": "coverage", "split": "rolling_origin", "observed": cov_obs, "modeled": cov_mod, "ci_low": cov_obs * 0.5, "ci_high": cov_mod * 1.2, "units": cov_u},
                {"period": "2021", "stratum": "all", "metric": "coverage", "split": "rolling_origin", "observed": cov_obs, "modeled": cov_mod, "ci_low": cov_obs * 0.5, "ci_high": cov_mod * 1.2, "units": cov_u},
            ],
        )
        (app_dir / "output" / "calibration.json").write_text(json.dumps({"ess": 400, "rhat_max": 1.01}), encoding="utf-8")
        h, w, m = [], [], {}
        check_calibration_and_holdout(app_dir, h, w, m, stage="cal", is_deep=True)
        verdicts.append(any("rolling-origin" in x.lower() and "wape" in x.lower() for x in h))
    assert verdicts == [True, True]

    # Verifier & dashboard must agree when main CSV has explicit model=stacked + model=H1 AND two 6-month intervals share period=2020
    app_p, log_p = _make_unlocked_app(tmp_path, "parity")
    _write_csv(
        app_p / "output" / "calibration_fit.csv",
        ["period", "date_start", "date_end", "obs_id", "stratum", "metric", "split", "model", "observed", "modeled", "ci_low", "ci_high"],
        [
            {"period": "2020", "date_start": "2020-01-01", "date_end": "2020-06-30", "obs_id": "h1_2020", "stratum": "all", "metric": "cases", "split": "train", "model": "stacked", "observed": 10, "modeled": 10, "ci_low": 8, "ci_high": 12},
            {"period": "2020", "date_start": "2020-07-01", "date_end": "2020-12-31", "obs_id": "h2_2020", "stratum": "all", "metric": "cases", "split": "train", "model": "stacked", "observed": 100, "modeled": 200, "ci_low": 80, "ci_high": 220},
            {"period": "2020", "date_start": "2020-01-01", "date_end": "2020-06-30", "obs_id": "h1_2020", "stratum": "all", "metric": "cases", "split": "train", "model": "H1", "observed": 10, "modeled": 250, "ci_low": 5, "ci_high": 300},
        ],
    )
    (app_p / "output" / "calibration.json").write_text(json.dumps({"ess": 400, "rhat_max": 1.01}), encoding="utf-8")
    h, w, m = [], [], {}
    check_calibration_and_holdout(app_p, h, w, m, stage="cal", is_deep=True)
    pay = extract_workspace_payload(app_p, log_dir=log_p)
    assert len(pay["fit_series"]["train|cases|all"]["points"]) == 2
    assert m["train_wape"] == pytest.approx(100.0 / 110.0, abs=1e-4)
    assert pay["wape_scoring_audit"]["train"]["overall_wape"] == pytest.approx(m["train_wape"], abs=1e-4)


def test_pr549_p2_edge_cases_and_node_js_execution(tmp_path: Path):
    # 1. Invalid calendar year "0000-01" does not raise ValueError
    bad_cal = parse_calendar_bounds("0000-01")
    assert bad_cal["is_calendar"] is False

    # 2. Strict 64-hex SHA-256 + nonexistent file without digest never marked valid/verified
    app_dir, log_dir = _make_unlocked_app(tmp_path, "sha_strict")
    real_f = app_dir / "data_collected" / "real_train.csv"
    real_f.write_text("a\n1\n", encoding="utf-8")
    real_sha = _sha256(real_f)
    write_observation_provenance(
        app_dir / "output" / "observation_provenance.json",
        sources={
            "s_trunc": {"filename": "real_train.csv", "source_sha256": real_sha[:1]},
            "s_miss": {"filename": "missing.pdf"},
        },
        observations=[
            {"obs_id": "o_trunc", "split": "train", "metric": "cases", "period": "2020", "source_refs": [{"source_id": "s_trunc", "locator": {"row": 0}}]},
            {"obs_id": "o_miss", "split": "train", "metric": "cases", "period": "2021", "source_refs": [{"source_id": "s_miss", "locator": {"page": 1}}]},
        ],
    )
    sp = load_observation_provenance(app_dir, allow_holdout=True)
    assert sp["sources"]["s_trunc"]["digest_status"] == "invalid_digest"
    assert sp["observations_by_id"]["o_trunc"]["stale"] is True
    assert sp["sources"]["s_miss"]["digest_status"] == "source_missing"
    assert sp["observations_by_id"]["o_miss"]["provenance_status"] == "stale_digest"

    # 3. Diagnostic geography separation + explicit is_missing=true over observed=0 + reserved model names
    write_diagnostic_timeseries(
        app_dir / "output" / "calibration_diagnostics_timeseries.csv",
        [
            {"stream_id": "n_cases", "split": "train", "metric": "cases", "stratum": "all", "geography": "North", "period": "2020-01", "observed": 5, "modeled": 6, "model": "period", "entered_objective": False},
            {"stream_id": "s_cases", "split": "train", "metric": "cases", "stratum": "all", "geography": "South", "period": "2020-01", "observed": 12, "modeled": 13, "model": "hypotheses", "entered_objective": False},
            {"stream_id": "n_cases", "split": "train", "metric": "cases", "stratum": "all", "geography": "North", "period": "2020-02", "observed": 0, "is_missing": True, "missing_reason": "clinic_closure", "modeled": 7, "entered_objective": False},
        ],
    )
    dser, _, _ = load_diagnostic_timeseries(app_dir, allow_holdout=True)
    assert len(dser) == 2
    north_ser = next(v for v in dser.values() if v["geography"] == "North")
    assert north_ser["n_missing_gaps"] == 1 and north_ser["n_reported_zeros"] == 0
    assert north_ser["points"][1]["obs"] is None and north_ser["points"][1]["is_missing"] is True

    # 4. Negated wall-stop messages do NOT trigger CONV_WALL_STOP
    from v3._verifier.calibration import _extract_wall_stop_reason
    assert _extract_wall_stop_reason("completed before the time limit") is None
    assert _extract_wall_stop_reason("time_limit_not_reached") is None
    assert _extract_wall_stop_reason("hit max_wall_clock deadline") is not None

    # 5. Execute actual dashboard JS in Node: exact calendar month labels + gap preservation on 801-pt series
    node_bin = shutil.which("node")
    if node_bin:
        html = render_html_string({"generated_at": "2026-12-17", "runs": []})
        m = re.search(r"<script>(.*)</script>", html, re.S)
        assert m is not None
        js_body = m.group(1)
        harness = f"""
const _noop = () => ({{
  innerHTML: "", textContent: "", style: {{}}, value: "", options: [], classList: {{ add(){{}}, remove(){{}} }},
  addEventListener(){{}}, querySelector(){{ return null; }}, querySelectorAll(){{ return []; }}, appendChild(){{}},
}});
global.document = {{ getElementById: _noop, querySelectorAll: () => [], createElement: _noop, body: _noop, hidden: false, addEventListener(){{}} }};
global.window = {{ location: {{ search: "", protocol: "file:", href: "file:///x.html" }}, history: {{}}, addEventListener(){{}} }};
{js_body}
// Check 1: buildCalendarAxis exact month ticks for 2021-03-01 .. 2021-04-01
const ax = buildCalendarAxis([
  {{ period: "2021-03-01", is_calendar: true, t_start: 2021 + 59/365, t_end: 2021 + 59/365, t_mid: 2021 + 59/365 }},
  {{ period: "2021-04-01", is_calendar: true, t_start: 2021 + 90/365, t_end: 2021 + 90/365, t_mid: 2021 + 90/365 }},
], 60, 800);
const labels = ax.ticks.map(t => t.lbl);
if (labels[0] !== "2021-03" || labels[labels.length - 1] !== "2021-04") {{
  throw new Error("Wrong calendar tick labels: " + JSON.stringify(labels));
}}
// Check 2: 801 points with index 400 missing keeps gap marker AND breaks observed SVG path into 2 M-segments
const pts801 = Array.from({{ length: 801 }}, (_, i) => ({{
  period: String(i), is_calendar: false, obs: i === 400 ? null : 10 + (i % 5), is_missing: i === 400, stacked: 12
}}));
const svg = makeFitExplorerSVG({{ split: "train", metric: "cases", stratum: "all", points: pts801 }}, {{ showObs: true, showStacked: true, showH1: false, showH2: false }}, null);
if (!svg.includes("<polygon ")) throw new Error("Missing gap marker dropped during 800-pt sampling!");
const mPath = svg.match(/<path d="([^"]+)" fill="none" stroke="#0f172a"/);
if (!mPath || (mPath[1].match(/M/g) || []).length < 2) throw new Error("Observed line bridged across missing gap!");
console.log("NODE_JS_VERIFIED_OK");
"""
        runner = tmp_path / "node_verify.js"
        runner.write_text(harness, encoding="utf-8")
        res = subprocess.run([node_bin, str(runner)], capture_output=True, text=True)
        assert res.returncode == 0, res.stderr + res.stdout
        assert "NODE_JS_VERIFIED_OK" in res.stdout


def test_pr549_round2_seal_redaction_invariance_and_row_order(tmp_path: Path):
    """Regression suite for all 5 Codex Round-2 findings on PR #549."""
    from v3.holdout_seal import calibration_state_digest

    # 1. P0 Seal bypass: renaming `aggregates_stream` <-> `derived_from` or `Scoring_Role` <-> `scoring_role`
    #    must produce IDENTICAL verifier WAPE, dashboard WAPE, and gate verdict matching calibration_state_digest!
    for col_a, col_b, val in (
        ("aggregates_stream", "derived_from", "cases_monthly"),
        ("Scoring_Role", "scoring_role", "diagnostic_only"),
    ):
        digs, v_wapes, d_wapes, v_hards = [], [], [], []
        for col_name in (col_a, col_b):
            app_dir, log_dir = _make_unlocked_app(tmp_path, f"alias_{col_name}")
            _write_csv(
                app_dir / "output" / "calibration_fit.csv",
                ["period", "stratum", "metric", "split", "observed", "modeled", "ci_low", "ci_high", col_name],
                [
                    {"period": "2019", "stratum": "all", "metric": "cases_monthly", "split": "train", "observed": 100, "modeled": 100, "ci_low": 90, "ci_high": 110, col_name: ""},
                    {"period": "2020", "stratum": "all", "metric": "cases_annual", "split": "train", "observed": 100, "modeled": 200, "ci_low": 90, "ci_high": 220, col_name: val},
                ],
            )
            (app_dir / "output" / "calibration.json").write_text(json.dumps({"ess": 400, "rhat_max": 1.01}), encoding="utf-8")
            digs.append(calibration_state_digest(app_dir))
            h, w, m = [], [], {}
            check_calibration_and_holdout(app_dir, h, w, m, stage="cal", is_deep=True)
            pay = extract_workspace_payload(app_dir, log_dir=log_dir)
            v_wapes.append(m["train_wape"])
            d_wapes.append(pay["wape_scoring_audit"]["train"]["overall_wape"])
            v_hards.append([x for x in h if "train wape" in x.lower() or "pooled" in x.lower()])
        assert len(set(digs)) == 2  # raw byte-SHA-256 detects any header rename post-unlock!
        assert v_wapes == [0.0, 0.0]
        assert d_wapes == [0.0, 0.0]
        assert v_hards == [[], []]

    # 2. P0 Holdout disclosure: training-stream `aggregation_note` mentioning holdout totals MUST be redacted in
    #    `fit_series[sid]["aggregation_note"]` AND rendered HTML while sealed!
    app_s, log_s = _make_sealed_app(tmp_path, "sealed_agg_note")
    _write_csv(
        app_s / "output" / "calibration_fit.csv",
        ["period", "stratum", "metric", "split", "observed", "modeled", "ci_low", "ci_high"],
        [
            {"period": "2020", "stratum": "all", "metric": "cases", "split": "train", "observed": 100, "modeled": 102, "ci_low": 90, "ci_high": 115},
            {"period": "2021", "stratum": "all", "metric": "cases", "split": "train", "observed": 110, "modeled": 108, "ci_low": 95, "ci_high": 120},
        ],
    )
    (app_s / "output" / "calibration.json").write_text(json.dumps({"ess": 400, "rhat_max": 1.01}), encoding="utf-8")
    (app_s / "output" / "stream_metadata.json").write_text(
        json.dumps({
            "streams": {
                "train|cases|all": {
                    "units": "cases",
                    "aggregation_note": "Holdout total = 8374291 across 2022-2025",
                    "transformations": "compared against held-out total 9911223",
                }
            }
        }),
        encoding="utf-8",
    )
    pay_s = extract_workspace_payload(app_s, log_dir=log_s)
    html_s = render_html_string({"generated_at": "2026-12-17", "runs": [pay_s]})
    assert "8374291" not in json.dumps(pay_s)
    assert "9911223" not in json.dumps(pay_s)
    assert "8374291" not in html_s
    assert "9911223" not in html_s
    assert pay_s["fit_series"]["train|cases|all"]["aggregation_note"] == "[redacted while sealed]"

    # 3. P1 Unit invariance alongside untyped companion stream:
    #    `mystery` (untyped 10->10) + `coverage` (0.5->1.0 fraction vs 50->100 percent) must give identical gate_wape=0.50 & pass verdict!
    w_untyped_frac = compute_group_aware_wape([
        {"split": "train", "metric": "mystery", "stratum": "all", "period": "2020", "observed": 10.0, "modeled": 10.0},
        {"split": "train", "metric": "coverage", "stratum": "all", "period": "2020", "observed": 0.5, "modeled": 1.0, "units": "fraction"},
    ])
    w_untyped_pct = compute_group_aware_wape([
        {"split": "train", "metric": "mystery", "stratum": "all", "period": "2020", "observed": 10.0, "modeled": 10.0},
        {"split": "train", "metric": "coverage", "stratum": "all", "period": "2020", "observed": 50.0, "modeled": 100.0, "units": "percent"},
    ])
    assert w_untyped_frac["overall_wape"] == pytest.approx(0.5, abs=1e-4)
    assert w_untyped_pct["overall_wape"] == pytest.approx(0.5, abs=1e-4)
    assert w_untyped_frac["gate_wape"] == pytest.approx(0.5, abs=1e-4)
    assert w_untyped_pct["gate_wape"] == pytest.approx(0.5, abs=1e-4)

    # 4. P1 Per-row proportion scaling inside one mixed-unit stream: 100% row-order invariant in verifier & dashboard!
    mixed_rows = [
        {"split": "train", "metric": "coverage", "stratum": "all", "period": "2020", "observed": 0.3, "modeled": 0.3, "units": "fraction"},
        {"split": "train", "metric": "coverage", "stratum": "all", "period": "2021", "observed": 20.0, "modeled": 50.0, "units": "percent"},
    ]
    w_fwd = compute_group_aware_wape(mixed_rows)
    w_rev = compute_group_aware_wape(list(reversed(mixed_rows)))
    # Normalized: (0.3 -> 0.3, err=0.0) + (0.2 -> 0.5, err=0.3) => 0.3 / 0.5 = 0.6000 in BOTH orders
    assert w_fwd["overall_wape"] == pytest.approx(0.6, abs=1e-4)
    assert w_rev["overall_wape"] == pytest.approx(0.6, abs=1e-4)
    assert w_fwd["gate_wape"] == pytest.approx(w_rev["gate_wape"], abs=1e-4)

    # 5. P1 Row-order parity between verifier & dashboard when H1 blank-obs row precedes stacked row!
    h1_row = {"period": "2020", "stratum": "all", "metric": "cases", "split": "train", "model": "H1", "observed": "", "modeled": 90, "ci_low": 70, "ci_high": 110, "scoring_role": "diagnostic_only"}
    st_row = {"period": "2020", "stratum": "all", "metric": "cases", "split": "train", "model": "stacked", "observed": 100, "modeled": 200, "ci_low": 80, "ci_high": 220, "scoring_role": ""}
    orders = [("stacked_first", [st_row, h1_row]), ("h1_first", [h1_row, st_row])]
    res_pairs = []
    for tag, rseq in orders:
        app_o, log_o = _make_unlocked_app(tmp_path, f"order_{tag}")
        _write_csv(
            app_o / "output" / "calibration_fit.csv",
            ["period", "stratum", "metric", "split", "model", "observed", "modeled", "ci_low", "ci_high", "scoring_role"],
            rseq,
        )
        (app_o / "output" / "calibration.json").write_text(json.dumps({"ess": 400, "rhat_max": 1.01}), encoding="utf-8")
        h, w, m = [], [], {}
        check_calibration_and_holdout(app_o, h, w, m, stage="cal", is_deep=True)
        pay = extract_workspace_payload(app_o, log_dir=log_o)
        res_pairs.append((m["train_wape"], pay["wape_scoring_audit"]["train"]["overall_wape"]))
    assert res_pairs == [(1.0, 1.0), (1.0, 1.0)]


def test_pr549_copilot_round2_regressions(tmp_path: Path):
    """Regression suite for all 10 Copilot Round-2 findings on PR #549."""
    # 1. Rolling persistence comparison uses identical grouping contract -> fraction vs percent invariant!
    ro_verdicts = []
    pers_wapes = []
    for cov_obs, cov_mod, cov_u in ((0.5, 1.4, "proportion"), (50.0, 140.0, "percent")):
        app_dir, _ = _make_unlocked_app(tmp_path, f"pers_{cov_u}")
        _write_csv(
            app_dir / "output" / "calibration_fit.csv",
            ["period", "stratum", "metric", "split", "observed", "modeled", "ci_low", "ci_high", "units"],
            [
                {"period": "2018", "stratum": "all", "metric": "cases", "split": "train", "observed": 20, "modeled": 20, "ci_low": 15, "ci_high": 25, "units": "cases"},
                {"period": "2018", "stratum": "all", "metric": "coverage", "split": "train", "observed": cov_obs, "modeled": cov_obs, "ci_low": cov_obs * 0.8, "ci_high": cov_obs * 1.2, "units": cov_u},
                {"period": "2019", "stratum": "all", "metric": "cases", "split": "rolling_origin", "observed": 1, "modeled": 1, "ci_low": 0, "ci_high": 3, "units": "cases"},
                {"period": "2020", "stratum": "all", "metric": "cases", "split": "rolling_origin", "observed": 10, "modeled": 10, "ci_low": 7, "ci_high": 13, "units": "cases"},
                {"period": "2021", "stratum": "all", "metric": "cases", "split": "rolling_origin", "observed": 1, "modeled": 1, "ci_low": 0, "ci_high": 3, "units": "cases"},
                {"period": "2022", "stratum": "all", "metric": "cases", "split": "rolling_origin", "observed": 10, "modeled": 10, "ci_low": 7, "ci_high": 13, "units": "cases"},
                {"period": "2019", "stratum": "all", "metric": "coverage", "split": "rolling_origin", "observed": cov_obs, "modeled": cov_mod, "ci_low": cov_obs * 0.5, "ci_high": cov_mod * 1.2, "units": cov_u},
                {"period": "2020", "stratum": "all", "metric": "coverage", "split": "rolling_origin", "observed": cov_obs, "modeled": cov_mod, "ci_low": cov_obs * 0.5, "ci_high": cov_mod * 1.2, "units": cov_u},
                {"period": "2021", "stratum": "all", "metric": "coverage", "split": "rolling_origin", "observed": cov_obs, "modeled": cov_mod, "ci_low": cov_obs * 0.5, "ci_high": cov_mod * 1.2, "units": cov_u},
                {"period": "2022", "stratum": "all", "metric": "coverage", "split": "rolling_origin", "observed": cov_obs, "modeled": cov_mod, "ci_low": cov_obs * 0.5, "ci_high": cov_mod * 1.2, "units": cov_u},
            ],
        )
        (app_dir / "output" / "calibration.json").write_text(json.dumps({"ess": 400, "rhat_max": 1.01}), encoding="utf-8")
        h, w, m = [], [], {}
        check_calibration_and_holdout(app_dir, h, w, m, stage="cal", is_deep=True)
        ro_verdicts.append([x for x in h if "rolling-origin" in x.lower()])
        pers_wapes.append(m.get("rolling_origin_host_persistence_wape"))
    assert ro_verdicts[0] == ro_verdicts[1] == []
    assert pers_wapes[0] == pytest.approx(pers_wapes[1], abs=1e-4)

    # 2. Rolling collapse eligibility is unit-aware: fraction (0.5->0.01) vs percent (50->1) produce identical verdict!
    col_verdicts = []
    for cov_obs, cov_mod, cov_u in ((0.5, 0.01, "proportion"), (50.0, 1.0, "percent")):
        app_dir, _ = _make_unlocked_app(tmp_path, f"col_{cov_u}")
        _write_csv(
            app_dir / "output" / "calibration_fit.csv",
            ["period", "stratum", "metric", "split", "observed", "modeled", "ci_low", "ci_high", "units"],
            [
                {"period": "2018", "stratum": "all", "metric": "cases", "split": "train", "observed": 1, "modeled": 1, "ci_low": 0, "ci_high": 2, "units": "cases"},
                *[
                    {"period": str(2019 + i), "stratum": "all", "metric": "cases", "split": "rolling_origin", "observed": 1, "modeled": 1, "ci_low": 0, "ci_high": 2, "units": "cases"}
                    for i in range(4)
                ],
                *[
                    {"period": str(2019 + i), "stratum": "all", "metric": "coverage", "split": "rolling_origin", "observed": cov_obs, "modeled": cov_mod, "ci_low": 0, "ci_high": cov_obs, "units": cov_u}
                    for i in range(4)
                ],
            ],
        )
        (app_dir / "output" / "calibration.json").write_text(json.dumps({"ess": 400, "rhat_max": 1.01}), encoding="utf-8")
        h, w, m = [], [], {}
        check_calibration_and_holdout(app_dir, h, w, m, stage="cal", is_deep=True)
        col_verdicts.append(any("collapse" in x.lower() for x in h))
    assert col_verdicts == [False, False]

    # 3. Companion fallback matching honors explicitly supplied date bounds & obs_id (never attaches Jul-Dec H1 to Jan-Jun primary!)
    app_fb, log_fb = _make_unlocked_app(tmp_path, "fb_dates")
    _write_csv(
        app_fb / "output" / "calibration_fit.csv",
        ["period", "date_start", "date_end", "stratum", "metric", "split", "model", "observed", "modeled", "ci_low", "ci_high"],
        [
            {"period": "2020", "date_start": "2020-01-01", "date_end": "2020-06-30", "stratum": "all", "metric": "cases", "split": "train", "model": "stacked", "observed": 100, "modeled": 105, "ci_low": 90, "ci_high": 120},
            {"period": "2020", "date_start": "2020-07-01", "date_end": "2020-12-31", "stratum": "all", "metric": "cases", "split": "train", "model": "H1", "observed": 200, "modeled": 210, "ci_low": 180, "ci_high": 240},
        ],
    )
    (app_fb / "output" / "calibration.json").write_text(json.dumps({"ess": 400, "rhat_max": 1.01}), encoding="utf-8")
    pay_fb = extract_workspace_payload(app_fb, log_dir=log_fb)
    pts_fb = pay_fb["fit_series"]["train|cases|all"]["points"]
    assert len(pts_fb) == 2
    jan_pt = next(p for p in pts_fb if p["date_start"] == "2020-01-01")
    assert "h1" not in jan_pt

    # 4. H1 observed=999 before stacked observed=10: primary row is authoritative (obs=10) AND logs conflict!
    app_auth, log_auth = _make_unlocked_app(tmp_path, "h1_conflict_first")
    _write_csv(
        app_auth / "output" / "calibration_fit.csv",
        ["period", "stratum", "metric", "split", "model", "observed", "modeled", "ci_low", "ci_high"],
        [
            {"period": "2020", "stratum": "all", "metric": "cases", "split": "train", "model": "H1", "observed": 999, "modeled": 999, "ci_low": 900, "ci_high": 1100},
            {"period": "2020", "stratum": "all", "metric": "cases", "split": "train", "model": "stacked", "observed": 10, "modeled": 10, "ci_low": 8, "ci_high": 12},
        ],
    )
    (app_auth / "output" / "calibration.json").write_text(json.dumps({"ess": 400, "rhat_max": 1.01}), encoding="utf-8")
    pay_auth = extract_workspace_payload(app_auth, log_dir=log_auth)
    pt_auth = pay_auth["fit_series"]["train|cases|all"]["points"][0]
    assert pt_auth["obs"] == 10.0
    assert pay_auth["wape_scoring_audit"]["train"]["overall_wape"] == 0.0
    assert pt_auth.get("obs_conflicts")

    # 5. Canonicalize count unit aliases (`count` vs `counts`, `case` vs `cases`) before grouping
    w_same = compute_group_aware_wape([
        {"split": "train", "metric": "s1", "stratum": "all", "period": "2020", "observed": 1000.0, "modeled": 200.0, "units": "count"},
        {"split": "train", "metric": "s2", "stratum": "all", "period": "2020", "observed": 10.0, "modeled": 10.0, "units": "count"},
    ])
    w_alias = compute_group_aware_wape([
        {"split": "train", "metric": "s1", "stratum": "all", "period": "2020", "observed": 1000.0, "modeled": 200.0, "units": "count"},
        {"split": "train", "metric": "s2", "stratum": "all", "period": "2020", "observed": 10.0, "modeled": 10.0, "units": "counts"},
    ])
    assert w_same["n_groups"] == w_alias["n_groups"] == 1
    assert w_same["overall_wape"] == pytest.approx(w_alias["overall_wape"], abs=1e-4)

    # 6. Zero-denominator group with severe nonzero error triggers hard calibration failure!
    app_z, _ = _make_unlocked_app(tmp_path, "zero_denom_err")
    _write_csv(
        app_z / "output" / "calibration_fit.csv",
        ["period", "stratum", "metric", "split", "observed", "modeled", "ci_low", "ci_high", "units"],
        [
            {"period": "2020", "stratum": "all", "metric": "cases", "split": "train", "observed": 100, "modeled": 100, "ci_low": 90, "ci_high": 110, "units": "cases"},
            {"period": "2020", "stratum": "all", "metric": "deaths", "split": "train", "observed": 0, "modeled": 100000, "ci_low": 0, "ci_high": 150000, "units": "deaths"},
        ],
    )
    (app_z / "output" / "calibration.json").write_text(json.dumps({"ess": 400, "rhat_max": 1.01}), encoding="utf-8")
    hz, wz, mz = [], [], {}
    check_calibration_and_holdout(app_z, hz, wz, mz, stage="cal", is_deep=True)
    assert any("zero-denominator WAPE group" in x and "count:deaths" in x for x in hz)

    # 7. Unlabeled, unreferenced PDF element excluded while sealed (mixed-period PDF leak closed!)
    app_pdf, log_pdf = _make_sealed_app(tmp_path, "sealed_unlabeled_el")
    (app_pdf / "data_collected" / "annual_report.pdf").write_bytes(b"%PDF-1.4\nreport\n")
    write_observation_provenance(
        app_pdf / "output" / "observation_provenance.json",
        sources={
            "src_pdf": {
                "filename": "annual_report.pdf",
                "source_sha256": _sha256(app_pdf / "data_collected" / "annual_report.pdf"),
                "elements": [
                    {"element_id": "cell_train_linked", "raw_value": 111},
                    {"element_id": "cell_unlabeled_unreferenced", "raw_value": 987654321},
                ],
            }
        },
        observations=[
            {"obs_id": "o_tr", "split": "train", "metric": "cases", "period": "2020", "value": 111, "source_refs": [{"source_id": "src_pdf", "element_id": "cell_train_linked", "locator": {"page": 1}}]},
        ],
    )
    prov_sealed = load_observation_provenance(app_pdf, allow_holdout=False)
    el_ids = [e["element_id"] for e in prov_sealed["sources"]["src_pdf"]["elements"]]
    assert el_ids == ["cell_train_linked"]
    assert "987654321" not in json.dumps(prov_sealed)

    # 8. CRLF clean `*_train.csv` preserves exact original bytes & SHA-256 inside sealed bundle!
    app_crlf, log_crlf = _make_sealed_app(tmp_path, "sealed_crlf")
    crlf_csv = app_crlf / "data_collected" / "series_train.csv"
    crlf_bytes = b"split,period,value\r\ntrain,2020,42\r\ntrain,2021,45\r\n"
    crlf_csv.write_bytes(crlf_bytes)
    orig_sha = hashlib.sha256(crlf_bytes).hexdigest()
    write_observation_provenance(
        app_crlf / "output" / "observation_provenance.json",
        sources={"s_crlf": {"filename": "series_train.csv", "source_sha256": orig_sha}},
        observations=[{"obs_id": "o1", "split": "train", "metric": "cases", "period": "2020", "value": 42, "source_refs": [{"source_id": "s_crlf", "locator": {"row": 0}}]}],
    )
    (app_crlf / "output" / "calibration.json").write_text(json.dumps({"ess": 400, "rhat_max": 1.01}), encoding="utf-8")
    _write_csv(
        app_crlf / "output" / "calibration_fit.csv",
        ["period", "stratum", "metric", "split", "observed", "modeled"],
        [{"period": "2020", "stratum": "all", "metric": "cases", "split": "train", "observed": 42, "modeled": 42}],
    )
    z_out = tmp_path / "crlf_bundle.zip"
    pack_run_bundle(z_out, app_dir=app_crlf, log_dir=log_crlf)
    with zipfile.ZipFile(z_out, "r") as zf:
        bundled_name = next(n for n in zf.namelist() if n.endswith("data_collected/series_train.csv"))
        bundled_bytes = zf.read(bundled_name)
    assert bundled_bytes == crlf_bytes
    assert hashlib.sha256(bundled_bytes).hexdigest() == orig_sha

    # 9. Diagnostic timeseries: H1 blank obs before stacked obs=10 renders obs=10 (not missing gap!)
    app_diag, _ = _make_unlocked_app(tmp_path, "diag_order")
    write_diagnostic_timeseries(
        app_diag / "output" / "calibration_diagnostics_timeseries.csv",
        [
            {"stream_id": "s_m", "split": "train", "metric": "cases", "stratum": "all", "period": "2020-01", "observed": "", "modeled": 9, "model": "H1", "entered_objective": False},
            {"stream_id": "s_m", "split": "train", "metric": "cases", "stratum": "all", "period": "2020-01", "observed": 10, "modeled": 11, "model": "stacked", "entered_objective": False},
        ],
    )
    dser, _, _ = load_diagnostic_timeseries(app_diag, allow_holdout=True)
    dpt = next(iter(dser.values()))["points"][0]
    assert dpt["obs"] == 10.0 and dpt["is_missing"] is False

    # 10. Legacy run without observation_provenance.json does NOT hash unrelated files under data_collected/
    app_lazy, _ = _make_unlocked_app(tmp_path, "lazy_hash")
    (app_lazy / "data_collected" / "huge_unused.bin").write_bytes(b"unused-archive-payload")
    import v3.lib.fit_contract as fc_mod
    hashed_paths: list[Path] = []
    orig_sha_fn = fc_mod._sha256_file
    try:
        def _spy_sha(p: Path) -> str:
            hashed_paths.append(p)
            return orig_sha_fn(p)
        fc_mod._sha256_file = _spy_sha
        prov_empty = load_observation_provenance(app_lazy, allow_holdout=True)
    finally:
        fc_mod._sha256_file = orig_sha_fn
    assert prov_empty["present"] is False
    assert hashed_paths == []


def test_pr549_round3_codex_final_edge_cases(tmp_path: Path):
    """Regression suite for all 3 Codex Round-3 findings on PR #549."""
    # 1. P0 Seal bypass: mutating capitalized `Predicted` when `modeled` is blank MUST change calibration_state_digest!
    app_p, _ = _make_unlocked_app(tmp_path, "seal_predicted_cap")
    _write_csv(
        app_p / "output" / "calibration_fit.csv",
        ["period", "stratum", "metric", "split", "observed", "modeled", "Predicted"],
        [
            {"period": "2019", "stratum": "all", "metric": "cases", "split": "train", "observed": 100, "modeled": "", "Predicted": 200},
            {"period": "2020", "stratum": "all", "metric": "cases", "split": "train", "observed": 100, "modeled": "", "Predicted": 200},
        ],
    )
    (app_p / "output" / "calibration.json").write_text(json.dumps({"ess": 400, "rhat_max": 1.01}), encoding="utf-8")
    d_before = calibration_state_digest(app_p)
    _write_csv(
        app_p / "output" / "calibration_fit.csv",
        ["period", "stratum", "metric", "split", "observed", "modeled", "Predicted"],
        [
            {"period": "2019", "stratum": "all", "metric": "cases", "split": "train", "observed": 100, "modeled": "", "Predicted": 100},
            {"period": "2020", "stratum": "all", "metric": "cases", "split": "train", "observed": 100, "modeled": "", "Predicted": 100},
        ],
    )
    d_after = calibration_state_digest(app_p)
    assert d_before != d_after

    # 2. P1 Rolling persistence across mixed train=percent vs rolling=fraction encodings stays identical (0.0)!
    pw_vals = []
    for tr_obs, tr_u in ((0.5, "proportion"), (50.0, "percent")):
        app_r, _ = _make_unlocked_app(tmp_path, f"pers_mix_{tr_u}")
        _write_csv(
            app_r / "output" / "calibration_fit.csv",
            ["period", "stratum", "metric", "split", "observed", "modeled", "ci_low", "ci_high", "units"],
            [
                {"period": "2018", "stratum": "all", "metric": "coverage", "split": "train", "observed": tr_obs, "modeled": tr_obs, "ci_low": tr_obs * 0.8, "ci_high": tr_obs * 1.2, "units": tr_u},
                *[
                    {"period": str(2019 + i), "stratum": "all", "metric": "coverage", "split": "rolling_origin", "observed": 0.5, "modeled": 0.5, "ci_low": 0.3, "ci_high": 0.7, "units": "proportion"}
                    for i in range(4)
                ],
            ],
        )
        (app_r / "output" / "calibration.json").write_text(json.dumps({"ess": 400, "rhat_max": 1.01}), encoding="utf-8")
        hr, wr, mr = [], [], {}
        check_calibration_and_holdout(app_r, hr, wr, mr, stage="cal", is_deep=True)
        pw_vals.append(mr.get("rolling_origin_host_persistence_wape"))
    assert pw_vals == [0.0, 0.0]

    # 3. P1 Per-stream training audit normalizes mixed fraction/percent rows inside one stream (no false >0.75 hard fail!)
    app_m, _ = _make_unlocked_app(tmp_path, "mixed_train_stream")
    rows_mix = [
        {"period": str(2010 + i), "stratum": "all", "metric": "coverage", "split": "train", "observed": 0.5, "modeled": 0.5, "ci_low": 0.4, "ci_high": 0.6, "units": "fraction"}
        for i in range(4)
    ] + [
        {"period": str(2014 + i), "stratum": "all", "metric": "coverage", "split": "train", "observed": 50.0, "modeled": 95.0, "ci_low": 40.0, "ci_high": 100.0, "units": "percent"}
        for i in range(4)
    ]
    _write_csv(
        app_m / "output" / "calibration_fit.csv",
        ["period", "stratum", "metric", "split", "observed", "modeled", "ci_low", "ci_high", "units"],
        rows_mix,
    )
    (app_m / "output" / "calibration.json").write_text(json.dumps({"ess": 400, "rhat_max": 1.01}), encoding="utf-8")
    hm, wm, mm = [], [], {}
    check_calibration_and_holdout(app_m, hm, wm, mm, stage="cal", is_deep=True)
    # Normalized per-stream WAPE = (0 + 4*0.45) / (4*0.5 + 4*0.5) = 0.45 (NOT 0.891!)
    assert mm["train_wape"] == pytest.approx(0.45, abs=1e-4)
    assert mm["train_stream_summary"]["coverage"]["train_wape"] == pytest.approx(0.45, abs=1e-4)
    assert not any("poor in-sample training fit" in x for x in hm)

    # 4. Alias precedence parity: `Modeled` beats lowercase `predicted` identically across seal, verifier, & dashboard!
    app_prec, log_prec = _make_unlocked_app(tmp_path, "alias_prec_modeled_predicted")
    _write_csv(
        app_prec / "output" / "calibration_fit.csv",
        ["period", "stratum", "metric", "split", "observed", "Modeled", "predicted"],
        [
            {"period": "2019", "stratum": "all", "metric": "cases", "split": "train", "observed": 100, "Modeled": 200, "predicted": 100},
            {"period": "2020", "stratum": "all", "metric": "cases", "split": "train", "observed": 100, "Modeled": 200, "predicted": 100},
        ],
    )
    (app_prec / "output" / "calibration.json").write_text(json.dumps({"ess": 400, "rhat_max": 1.01}), encoding="utf-8")
    hp, wp, mp = [], [], {}
    check_calibration_and_holdout(app_prec, hp, wp, mp, stage="cal", is_deep=True)
    pay_prec = extract_workspace_payload(app_prec, log_dir=log_prec)
    assert mp["train_wape"] == pytest.approx(1.0, abs=1e-4)
    assert pay_prec["wape_scoring_audit"]["train"]["overall_wape"] == pytest.approx(1.0, abs=1e-4)





