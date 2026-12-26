"""Black-box acceptance & regression tests for Milestone 2 (v5.3.5, #606): Stage-1 provenance & DMB backfill.

100% synthetic, domain-free, deterministic, Python 3.10+ AST compatible, <= 140-char lines,
and safe under both normal Python and `python -O`.
"""
from __future__ import annotations

import ast
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd
import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tests.test_v5_stage1_and_dmb_export import _build_e2e_bundle, _write_stage1_staging
from v3.host_cleanroom import compute_bundle_digest, read_text_nofollow, write_text_atomic
from v3.host_runner import Stage2aEvalConfig, evaluate_stage2a_bundle
from v3.lib.dmb_format import (
    backfill_stage1_data_manifest,
    build_dmb_bibliography,
    build_stage1_data_manifest,
)
from v3.lib.v5_audit_helpers import (
    STAGE1_VISIBLE_SOURCE_KEYS,
    is_valid_evidence_ref,
    parse_vintage_year,
    sanitize_visible_sources,
    scan_visible_for_holdout_leak,
    validate_literature_evidence,
    validate_source_file_bindings,
    validate_source_file_path,
)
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
from v3.v5_stage1 import (
    STAGE1_ACQUISITION_PROMPT,
    _run_stage1_attempts,
    build_stage1_acquisition_prompt,
    run_stage1_and_seal,
    seal_stage1_acquisition,
)

_OBS_10 = pd.DataFrame({
    "period": list(range(2015, 2025)),
    "cases": [100.0 + 10.0 * i for i in range(8)] + [20330.1234, 20340.5678],
})

_VALID_EV_CSV = (
    "parameter,value,low,high,unit,population,endpoint,follow_up_window,source_url_or_doi\n"
    "eff_a,0.45,0.30,0.60,proportion,cohort_a,primary_event,2_years,https://doi.org/10.1000/test.eff.01\n"
)


def _bound_sources(*extra_entries: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    return {
        "sources": [
            {
                "url": "https://example.org/registry/v1",
                "file": "observations.csv",
                "vintage_year": 2024,
                "retrieval_note": "Downloaded table A1",
            },
            *extra_entries,
        ]
    }


# ---------------------------------------------------------------------------
# 1. Real _run_stage1_attempts -> seal_stage1_acquisition Seam & Retry
# ---------------------------------------------------------------------------


def test_stage1_attempts_seam_requires_evidence_and_recovers_via_retry(tmp_path: Path) -> None:
    """Missing literature_evidence.csv or 'file' binding fails attempt 0 and recovers via bounded retry."""
    # A. Missing literature_evidence.csv on attempt 0 -> retry prompt diagnoses defect -> succeeds on attempt 1
    stg_a, app_a, st_a, v_a = tmp_path / "stg_a", tmp_path / "app_a", tmp_path / "st_a", tmp_path / "v_a"
    for d in (stg_a / "data_collected", app_a, st_a, v_a):
        d.mkdir(parents=True, exist_ok=True)
    prompts_a: list[str] = []

    def acq_missing_ev_then_fix(prompt: str, staging_dir: Path) -> Mapping[str, Any]:
        prompts_a.append(prompt)
        extra = {"literature_evidence.csv": _VALID_EV_CSV} if len(prompts_a) == 2 else None
        _write_stage1_staging(staging_dir, obs_df=_OBS_10, sources=_bound_sources(), extra_files=extra)
        return {"rc": 0}

    spec_a = _run_stage1_attempts(
        "Study brief", acq_missing_ev_then_fix, (stg_a, app_a, st_a, v_a), require_evidence=True
    )
    assert spec_a.is_file()
    assert len(prompts_a) == 2
    assert "literature_evidence.csv" in prompts_a[1]
    assert (app_a / "data_collected" / "literature_evidence.csv").is_file()
    assert (app_a / "data_collected" / "manifest.json").is_file()

    # B. Missing 'file' binding for staged driver on attempt 0 -> retry adds driver binding -> succeeds
    app_b, st_b, v_b = tmp_path / "app_b", tmp_path / "st_b", tmp_path / "v_b"
    drv_df = pd.DataFrame({"period": list(range(2015, 2025)), "cov_idx": [0.1 * i for i in range(10)]})
    prompts_b: list[str] = []

    def acq_missing_binding_then_fix(prompt: str, staging_dir: Path) -> Mapping[str, Any]:
        prompts_b.append(prompt)
        srcs = (
            _bound_sources()
            if len(prompts_b) == 1
            else _bound_sources({"citation": "Covariate table", "file": "drivers/cov.csv", "retrieval_note": "Derived"})
        )
        _write_stage1_staging(
            staging_dir,
            obs_df=_OBS_10,
            sources=srcs,
            drivers={"cov": drv_df},
            extra_files={"literature_evidence.csv": _VALID_EV_CSV},
        )
        return {"rc": 0}

    spec_b = run_stage1_and_seal(
        "Study brief B", app_b, st_b, v_b, acquire_fn=acq_missing_binding_then_fix, prepared_intake=False
    )
    assert spec_b.is_file()
    assert len(prompts_b) == 2
    assert "drivers/cov.csv" in prompts_b[1]
    vis_srcs = json.loads((app_b / "data_collected" / "sources.json").read_text(encoding="utf-8"))
    assert {e.get("file") for e in vis_srcs["sources"]} == {"observations.csv", "drivers/cov.csv"}

    # C. Security errors (symlink on literature_evidence.csv) fail closed on attempt 0 with zero retry
    sym_calls = 0
    decoy = tmp_path / "decoy_ev.csv"
    decoy.write_text(_VALID_EV_CSV, encoding="utf-8")

    def acq_sym_ev(prompt: str, staging_dir: Path) -> Mapping[str, Any]:
        nonlocal sym_calls
        sym_calls += 1
        _write_stage1_staging(staging_dir, obs_df=_OBS_10, sources=_bound_sources())
        (staging_dir / "data_collected" / "literature_evidence.csv").symlink_to(decoy)
        return {"rc": 0}

    with pytest.raises(SchemaError, match="[Ss]ymlink"):
        run_stage1_and_seal("Sym brief", tmp_path / "sy_a", tmp_path / "sy_s", tmp_path / "sy_v", acquire_fn=acq_sym_ev)
    assert sym_calls == 1

    # D. Two sequential SchemaErrors (e.g. bad probe_levers then NaN observation) recover on attempt 2 (3rd try);
    #    retry prompt carries original study brief, check-all guidance, and log-avoidance directive.
    app_d, st_d, v_d = tmp_path / "app_d", tmp_path / "st_d", tmp_path / "v_d"
    prompts_d: list[str] = []

    def acq_two_defects_then_fix(prompt: str, staging_dir: Path) -> Mapping[str, Any]:
        prompts_d.append(prompt)
        n = len(prompts_d)
        obs = _OBS_10.copy()
        if n <= 2:
            obs.loc[0, "cases"] = float("nan")
        prop_levers: Any = [["L1"]] if n == 1 else ["L1"]
        _write_stage1_staging(
            staging_dir,
            obs_df=obs,
            sources=_bound_sources(),
            proposal={
                "targets": ["cases"], "scenarios": ["baseline", "arm_a"], "baseline_scenario": "baseline",
                "active_scenario": "arm_a", "claim_ids": ["c1"], "policy_claim_ids": ["c1"],
                "probe_levers": prop_levers, "periods_per_year": 1.0, "discount_rate": 0.03,
                "driver_mode": "frozen_at_origin",
            },
            extra_files={"literature_evidence.csv": _VALID_EV_CSV},
        )
        return {"rc": 0}

    spec_d = run_stage1_and_seal("Sequential brief D", app_d, st_d, v_d, acquire_fn=acq_two_defects_then_fix)
    assert spec_d.is_file() and len(prompts_d) == 3
    assert "probe_levers[0]" in prompts_d[1] and "Sequential brief D" in prompts_d[1]
    assert "Do not inspect prior attempt logs" in prompts_d[1] and "never impute" in prompts_d[1]
    assert "NaN or infinite" in prompts_d[2] and "Sequential brief D" in prompts_d[2]

    # E. Persistent SchemaError fails closed after 3 total attempts (bounded retries, never infinite)
    fail_calls = 0

    def acq_always_nan(prompt: str, staging_dir: Path) -> Mapping[str, Any]:
        nonlocal fail_calls
        fail_calls += 1
        obs = _OBS_10.copy()
        obs.loc[0, "cases"] = float("nan")
        _write_stage1_staging(
            staging_dir, obs_df=obs, sources=_bound_sources(), extra_files={"literature_evidence.csv": _VALID_EV_CSV}
        )
        return {"rc": 0}

    with pytest.raises(SchemaError, match="NaN or infinite"):
        run_stage1_and_seal("Fail brief E", tmp_path / "fe_a", tmp_path / "fe_s", tmp_path / "fe_v", acquire_fn=acq_always_nan)
    assert fail_calls == 3

    # F. Pre-existing sealed vault/holdout.csv fails closed on attempt 0 with zero retry
    sealed_calls = 0
    stg_s, app_s, st_s, v_s = tmp_path / "sl_stg", tmp_path / "sl_a", tmp_path / "sl_s", tmp_path / "sl_v"
    for d in (stg_s / "data_collected", app_s, st_s, v_s):
        d.mkdir(parents=True, exist_ok=True)
    (v_s / "holdout.csv").write_text("period,cases\n2024,10\n", encoding="utf-8")

    def acq_sealed(prompt: str, staging_dir: Path) -> Mapping[str, Any]:
        nonlocal sealed_calls
        sealed_calls += 1
        return {"rc": 0}

    with pytest.raises(SchemaError, match="already sealed"):
        _run_stage1_attempts("Sealed brief", acq_sealed, (stg_s, app_s, st_s, v_s), require_evidence=True)
    assert sealed_calls == 1


def test_prepared_intake_succeeds_without_literature_evidence_or_file_bindings(tmp_path: Path) -> None:
    """prepared_intake=True (and direct seal_stage1_acquisition default) retains legacy compatibility."""
    app_p, st_p, v_p = tmp_path / "prep_app", tmp_path / "prep_st", tmp_path / "prep_v"
    drv_df = pd.DataFrame({"period": list(range(2015, 2025)), "cov_idx": [1.0] * 10})
    _write_stage1_staging(app_p, obs_df=_OBS_10, drivers={"cov": drv_df})
    assert not (app_p / "data_collected" / "literature_evidence.csv").exists()

    spec_p = run_stage1_and_seal("Prepared study", app_p, st_p, v_p, prepared_intake=True)
    assert spec_p.is_file()
    assert (v_p / "holdout.csv").is_file()
    assert (app_p / "data_collected" / "manifest.json").is_file()
    assert not (app_p / "data_collected" / "literature_evidence.csv").exists()


def test_stage1_prompt_requests_provenance_and_respects_budget(tmp_path: Path) -> None:
    prompt = build_stage1_acquisition_prompt("Evaluate scenario impact on annual cases.", tmp_path / "stg")
    assert len(prompt.encode("utf-8")) <= 2500
    assert "v3.lib" not in prompt
    for tok in ("file", "vintage_year", "literature_evidence.csv", "source_url_or_doi", "follow_up_window"):
        assert tok in prompt or tok in STAGE1_ACQUISITION_PROMPT


# ---------------------------------------------------------------------------
# 2. validate_literature_evidence & Reference Validation
# ---------------------------------------------------------------------------


def test_validate_literature_evidence_bounds_refs_duplicates_and_small_rates(tmp_path: Path) -> None:
    # Missing & empty when required=True vs required=False
    miss = tmp_path / "missing_ev.csv"
    assert validate_literature_evidence(miss, required=False) is None
    with pytest.raises(SchemaError, match="missing"):
        validate_literature_evidence(miss, required=True)

    empty = tmp_path / "empty_ev.csv"
    empty.write_text(
        "parameter,value,low,high,unit,population,endpoint,follow_up_window,source_url_or_doi\n",
        encoding="utf-8",
    )
    with pytest.raises(SchemaError, match="at least 1 row"):
        validate_literature_evidence(empty, required=True)

    # Valid URL, DOI (bare, prefixed, parenthesized), PMID variants accepted
    for ref in (
        "https://example.org/studies/2024",
        "http://data.example.org:8080/series?id=1",
        "10.1016/S0140-6736(20)30183-5",
        "doi:10.1056/NEJMoa2407001",
        "https://doi.org/10.1000/xyz.123",
        "pmid:12345678",
        "PMID 87654321",
        "https://pubmed.ncbi.nlm.nih.gov/12345678/",
    ):
        assert is_valid_evidence_ref(ref) is True, ref

    # Bare prose / blank refs rejected
    for bad_ref in ("", "   ", "memory", "clinical opinion", "assumption", "N/A", "Smith et al. 2024"):
        assert is_valid_evidence_ref(bad_ref) is False, bad_ref
        p_bad = tmp_path / "bad_ref.csv"
        p_bad.write_text(
            "parameter,value,low,high,unit,population,endpoint,follow_up_window,source_url_or_doi\n"
            f"eff,0.5,0.3,0.7,proportion,all_ages,outcome,1y,{bad_ref}\n",
            encoding="utf-8",
        )
        with pytest.raises(SchemaError):
            validate_literature_evidence(p_bad, required=True)

    # One-sided bound checks: low > value (with blank high) and value > high (with blank low) + low > high
    for idx, row in enumerate((
        "eff,0.4,0.6,,proportion,all,endp,1y,https://doi.org/10.1000/a",
        "eff,0.8,,0.5,proportion,all,endp,1y,https://doi.org/10.1000/a",
        "eff,0.5,0.7,0.3,proportion,all,endp,1y,https://doi.org/10.1000/a",
    )):
        p_bnd = tmp_path / f"bnd_{idx}.csv"
        p_bnd.write_text(
            "parameter,value,low,high,unit,population,endpoint,follow_up_window,source_url_or_doi\n" + row + "\n",
            encoding="utf-8",
        )
        with pytest.raises(SchemaError):
            validate_literature_evidence(p_bnd, required=True)

    # Exact duplicate row rejected
    p_dup = tmp_path / "dup.csv"
    p_dup.write_text(
        "parameter,value,low,high,unit,population,endpoint,follow_up_window,source_url_or_doi\n"
        "eff,0.5,0.3,0.7,proportion,all,endp,1y,https://doi.org/10.1000/a\n"
        "EFF,0.50,0.30,0.70,Proportion,ALL,ENDP,1Y,https://doi.org/10.1000/A\n",
        encoding="utf-8",
    )
    with pytest.raises(SchemaError, match="[Dd]uplicate"):
        validate_literature_evidence(p_dup, required=True)

    # Distinct small-rate rows (1e-13 vs 2e-13) and one-sided valid bounds are ACCEPTED
    p_small = tmp_path / "small.csv"
    p_small.write_text(
        "parameter,value,low,high,unit,population,endpoint,follow_up_window,source_url_or_doi\n"
        "tiny_rate,1e-13,,,per_person_day,all,onset,1y,pmid:12345678\n"
        "tiny_rate,2e-13,1e-13,,per_person_day,all,onset,1y,pmid:12345678\n"
        "upper_only,0.25,,0.50,proportion,all,onset,2y,10.1016/S0140-6736(20)30183-5\n",
        encoding="utf-8",
    )
    df_ok = validate_literature_evidence(p_small, required=True)
    assert df_ok is not None and len(df_ok) == 3
    assert df_ok.loc[0, "low"] == "" and df_ok.loc[0, "high"] == ""
    assert df_ok.loc[2, "low"] == "" and float(df_ok.loc[2, "high"]) == pytest.approx(0.50)


# ---------------------------------------------------------------------------
# 3. file & vintage_year Validation + Sanitization + Manifest Join
# ---------------------------------------------------------------------------


def test_source_file_path_bindings_and_vintage_year_validation(tmp_path: Path) -> None:
    assert STAGE1_VISIBLE_SOURCE_KEYS == ("url", "citation", "sha256", "file", "vintage_year")

    # Valid staged files
    data_dir = tmp_path / "data_collected"
    (data_dir / "drivers").mkdir(parents=True)
    (data_dir / "observations.csv").write_text("period,cases\n1,10\n", encoding="utf-8")
    (data_dir / "drivers" / "cov.csv").write_text("period,x\n1,2\n", encoding="utf-8")
    (data_dir / "literature_evidence.csv").write_text(_VALID_EV_CSV, encoding="utf-8")
    valid_set = {"observations.csv", "drivers/cov.csv", "literature_evidence.csv"}

    for good_p in ("observations.csv", "drivers/cov.csv", "literature_evidence.csv"):
        assert validate_source_file_path(good_p, valid_set, base_dir=data_dir) == good_p

    # Reject traversal, leading /, backslashes, non-canonical POSIX, unknown paths
    for bad_p in (
        "",
        "  ",
        "../observations.csv",
        "drivers/../observations.csv",
        "/observations.csv",
        "drivers\\cov.csv",
        "./observations.csv",
        "drivers//cov.csv",
        "drivers/.csv",
        "drivers/sub/cov.csv",
        "unknown.csv",
        "drivers/unknown.csv",
        123,
    ):
        with pytest.raises(SchemaError):
            validate_source_file_path(bad_p, valid_set, base_dir=data_dir)

    # Reject symlinked file
    ext = tmp_path / "ext.csv"
    ext.write_text("period,x\n1,2\n", encoding="utf-8")
    (data_dir / "drivers" / "sym.csv").symlink_to(ext)
    with pytest.raises(SchemaError, match="[Ss]ymlink"):
        validate_source_file_path("drivers/sym.csv", valid_set | {"drivers/sym.csv"}, base_dir=data_dir)

    # Multiple distinct valid URLs merged into the same dataset file are allowed and preserved in manifest.json
    for pair in (
        [{"url": "https://a.example.org/1", "file": "observations.csv"}, {"url": "https://b.example.org/2", "file": "observations.csv"}],
        [{"url": "https://b.example.org/2", "file": "observations.csv"}, {"url": "https://a.example.org/1", "file": "observations.csv"}],
    ):
        validate_source_file_bindings(pair, valid_files=valid_set, base_dir=data_dir, require_bindings=False)
        man_multi = build_stage1_data_manifest([("observations.csv", "sha256:aa", "obs")], {"sources": pair})
        assert man_multi["datasets"][0]["source_url"] == pair[0]["url"]
        assert man_multi["datasets"][0]["source_urls"] == [pair[0]["url"], pair[1]["url"]]

    # Identical URL or citation-only additional entry for same file does NOT conflict
    validate_source_file_bindings(
        [
            {"url": "https://a.example.org/1", "file": "observations.csv"},
            {"url": "https://a.example.org/1", "file": "observations.csv"},
            {"citation": "Supplementary annual note", "file": "observations.csv"},
            {"citation": "Driver source", "file": "drivers/cov.csv"},
        ],
        valid_files=valid_set,
        base_dir=data_dir,
        require_bindings=True,
    )

    # vintage_year normalization & rejections
    assert parse_vintage_year(None, strict=True) is None
    assert parse_vintage_year("", strict=True) is None
    assert parse_vintage_year(2024, strict=True) == 2024
    assert parse_vintage_year("2024", strict=True) == 2024
    assert parse_vintage_year(" 1999 ", strict=True) == 1999
    for bad_yr in (True, False, 2024.0, 1899, 2101, "1899", "2101", "24", "20245", "year", []):
        assert parse_vintage_year(bad_yr, strict=False) is None
        with pytest.raises(SchemaError):
            parse_vintage_year(bad_yr, strict=True)


def test_list_sources_and_string_or_int_vintage_year_end_to_end(tmp_path: Path) -> None:
    """List-formatted sources.json + int/str vintage_year work through Stage-1 seal, sanitize, and manifest."""
    # Direct sanitize_visible_sources check
    san = sanitize_visible_sources({
        "sources": [
            {
                "url": "https://example.org/a",
                "file": "observations.csv",
                "vintage_year": "2023",
                "retrieval_note": "secret note",
                "title": "Hidden",
            },
            {
                "citation": "Driver doc",
                "file": "drivers/cov.csv",
                "vintage_year": True,  # invalid bool dropped in sanitize
            },
        ]
    })
    assert san["sources"] == [
        {"url": "https://example.org/a", "file": "observations.csv", "vintage_year": 2023},
        {"citation": "Driver doc", "file": "drivers/cov.csv"},
    ]

    # End-to-end seal_stage1_acquisition with list-formatted sources.json and string vintage_year
    stg, app, st, v = tmp_path / "stg", tmp_path / "app", tmp_path / "st", tmp_path / "v"
    drv_df = pd.DataFrame({"period": list(range(2015, 2025)), "cov_idx": [float(i) for i in range(10)]})
    list_sources = [
        {
            "url": "https://example.org/obs",
            "file": "observations.csv",
            "vintage_year": "2024",
            "retrieval_note": "should stay in vault",
        },
        {
            "url": "https://example.org/cov",
            "file": "drivers/cov.csv",
            "vintage_year": 2022,
            "retrieval_note": "cov note",
        },
    ]
    _write_stage1_staging(
        stg,
        obs_df=_OBS_10,
        sources=list_sources,
        drivers={"cov": drv_df},
        extra_files={"literature_evidence.csv": _VALID_EV_CSV},
    )
    seal_stage1_acquisition(stg, app, st, v, require_evidence=True)
    man = json.loads((app / "data_collected" / "manifest.json").read_text(encoding="utf-8"))
    ds_map = {d["filename"]: d for d in man["datasets"]}
    assert ds_map["observations.csv"]["source_url"] == "https://example.org/obs"
    assert ds_map["observations.csv"]["vintage_year"] == 2024
    assert ds_map["drivers/cov.csv"]["source_url"] == "https://example.org/cov"
    assert ds_map["drivers/cov.csv"]["vintage_year"] == 2022
    assert ds_map["literature_evidence.csv"]["source_url"] == "https://doi.org/10.1000/test.eff.01"
    host_src = json.loads((v / "sources_host.json").read_text(encoding="utf-8"))
    assert host_src["sources"][0]["retrieval_note"] == "should stay in vault"

    # Invalid vintage_year in staging sources.json fails closed
    stg_bad = tmp_path / "stg_bad"
    _write_stage1_staging(
        stg_bad,
        obs_df=_OBS_10,
        sources=[{"url": "https://example.org/obs", "file": "observations.csv", "vintage_year": "24"}],
        extra_files={"literature_evidence.csv": _VALID_EV_CSV},
    )
    with pytest.raises(SchemaError, match="vintage_year"):
        seal_stage1_acquisition(stg_bad, tmp_path / "ba", tmp_path / "bs", tmp_path / "bv", require_evidence=True)


# ---------------------------------------------------------------------------
# 4. #597 Holdout Leak Injection in sources.json (file), manifest.json, & literature_evidence.csv
# ---------------------------------------------------------------------------


def test_597_holdout_leak_in_source_file_manifest_and_evidence_fails_before_vault(tmp_path: Path) -> None:
    obs_df = pd.DataFrame({
        "period": list(range(2016, 2026)),
        "cases": [100.0 + 10.0 * i for i in range(8)] + [614828.0, 428601.0],
    })
    drv_df = pd.DataFrame({"period": list(range(2016, 2026)), "x": [1.0] * 10})

    # A. Holdout number inside driver filename -> appears in sources.json `file` AND manifest.json -> fails before vault
    stg1, app1, st1, v1 = tmp_path / "s1", tmp_path / "a1", tmp_path / "st1", tmp_path / "v1"
    _write_stage1_staging(
        stg1,
        obs_df=obs_df,
        sources={
            "sources": [
                {"url": "https://example.org/obs", "file": "observations.csv"},
                {"url": "https://example.org/drv", "file": "drivers/614828.csv"},
            ]
        },
        drivers={"614828": drv_df},
        extra_files={"literature_evidence.csv": _VALID_EV_CSV},
    )
    with pytest.raises(SchemaError, match="holdout leak"):
        seal_stage1_acquisition(stg1, app1, st1, v1, require_evidence=True)
    assert not (v1 / "holdout.csv").exists()
    assert not (st1 / "stage1_seal_receipt.json").exists()

    # B. Holdout number directly in manifest.json visible text caught by scan_visible_for_holdout_leak
    hold_df = obs_df.iloc[8:].copy()
    vis_df = obs_df.iloc[:8].copy()
    with pytest.raises(SchemaError, match="manifest.json"):
        scan_visible_for_holdout_leak(
            hold_df,
            vis_df,
            ["cases"],
            {"manifest.json": json.dumps({"datasets": [{"filename": "observations.csv", "note": "428601"}]})},
            {},
            2023,
        )

    # C. Holdout number in literature_evidence.csv (value and text columns) fails before vault
    for tag, bad_ev in (
        (
            "ev_num",
            "parameter,value,low,high,unit,population,endpoint,follow_up_window,source_url_or_doi\n"
            "leaked_n,614828,,,cases,all,total,2024,https://doi.org/10.1000/a\n",
        ),
        (
            "ev_txt",
            "parameter,value,low,high,unit,population,endpoint,follow_up_window,source_url_or_doi\n"
            "eff 428601,0.5,,,proportion,all,total,2024,https://doi.org/10.1000/a\n",
        ),
    ):
        stg_e, app_e, st_e, v_e = tmp_path / f"s_{tag}", tmp_path / f"a_{tag}", tmp_path / f"st_{tag}", tmp_path / f"v_{tag}"
        _write_stage1_staging(
            stg_e,
            obs_df=obs_df,
            sources=_bound_sources(),
            extra_files={"literature_evidence.csv": bad_ev},
        )
        with pytest.raises(SchemaError, match="literature_evidence.csv"):
            seal_stage1_acquisition(stg_e, app_e, st_e, v_e, require_evidence=True)
        assert not (v_e / "holdout.csv").exists()
        assert not (app_e / "data_collected").exists()


# ---------------------------------------------------------------------------
# 5. ParameterSpec(unit, evidence_ref) -> ManifestV2 -> bibliography.json
# ---------------------------------------------------------------------------


def test_parameter_spec_unit_evidence_ref_backward_compat_and_bibliography(tmp_path: Path) -> None:
    # 1. Omitted when None (100% backward compatibility with pre-M2 manifest dicts)
    p_plain = ParameterSpec("rate", "calibrated", 0.1, 3.0)
    plain_d = p_plain.to_dict()
    assert "unit" not in plain_d and "evidence_ref" not in plain_d
    assert plain_d["name"] == "rate" and plain_d["lower"] == 0.1 and plain_d["upper"] == 3.0

    p_prov = ParameterSpec("eff_a", "calibrated", 0.1, 0.9, unit="proportion", evidence_ref="eff_a")
    assert p_prov.to_dict()["unit"] == "proportion" and p_prov.to_dict()["evidence_ref"] == "eff_a"

    for bad_kw in ({"unit": ""}, {"unit": "  "}, {"unit": 123}, {"evidence_ref": ""}, {"evidence_ref": 456}):
        with pytest.raises(SchemaError):
            ParameterSpec("x", "calibrated", 0.0, 1.0, **bad_kw)

    man = ManifestV2(
        schema_version=SCHEMA_VERSION,
        active_hypotheses=(HypothesisRef("H1", 1.0, "output/posterior_H1.npz", inference_kind="mcmc"),),
        rejected_hypotheses=(),
        engine=EngineSpec("deterministic_ode", "fixed_dt", probe_replicates=1),
        targets=(TargetSpec("cases", "observable"),),
        parameters=(p_plain, p_prov),
    )
    man_d = man.to_dict()
    assert "unit" not in man_d["parameters"][0] and "evidence_ref" not in man_d["parameters"][0]
    assert man_d["parameters"][1]["unit"] == "proportion" and man_d["parameters"][1]["evidence_ref"] == "eff_a"
    rt = ManifestV2.from_dict(man_d)
    assert rt.parameters[0].unit is None and rt.parameters[1].evidence_ref == "eff_a"

    # 2. Non-blocking on Stage-2a unlock when unit/evidence_ref are omitted
    app_s2a = tmp_path / "s2a_app"
    _build_e2e_bundle(app_s2a, bad_posterior=False)  # builds ParameterSpec without unit/evidence_ref
    obs_tr = pd.DataFrame({"period": [1, 2, 3, 4], "cases": [110.0, 120.0, 130.0, 140.0]})
    obs_rl = pd.DataFrame({"period": [5, 6], "cases": [150.0, 160.0]})
    s2a_res = evaluate_stage2a_bundle(
        app_s2a,
        Stage2aEvalConfig(origin=4, horizon=2, obs_train_df=obs_tr, obs_rolling_df=obs_rl, timeout_s=30),
    )
    assert s2a_res.manifest_ok is True and not s2a_res.decision.blocking_violations

    # 3. build_dmb_bibliography: follow_up_window, 6-tuple dedup, verified ref match vs assumption, posterior preserved
    bib = build_dmb_bibliography(
        {"sources": [{"url": "https://example.org/obs", "file": "observations.csv"}]},
        [
            {
                "parameter": "eff_a",
                "value": "0.40",
                "low": "0.30",
                "high": "0.50",
                "unit": "proportion",
                "population": "cohort_a",
                "endpoint": "incidence",
                "follow_up_window": "1_year",
                "source_url_or_doi": "https://doi.org/10.1000/eff.1",
            },
            # Exact 6-tuple duplicate -> deduped
            {
                "parameter": "eff_a",
                "value": "0.40",
                "low": "0.30",
                "high": "0.50",
                "unit": "proportion",
                "population": "cohort_a",
                "endpoint": "incidence",
                "follow_up_window": "1_year",
                "source_url_or_doi": "https://doi.org/10.1000/eff.1",
            },
            # Different follow_up_window -> kept!
            {
                "parameter": "eff_a",
                "value": "0.35",
                "low": "0.25",
                "high": "0.45",
                "unit": "proportion",
                "population": "cohort_a",
                "endpoint": "incidence",
                "follow_up_window": "3_years",
                "source_url_or_doi": "https://doi.org/10.1000/eff.1",
            },
            # Same ref, conflicting unit across rows -> ambiguous unit must NOT be attached to ref-only match
            {
                "parameter": "dur_a",
                "value": "10.0",
                "unit": "days",
                "population": "all",
                "endpoint": "duration",
                "follow_up_window": "na",
                "source_url_or_doi": "pmid:22222222",
            },
            {
                "parameter": "dur_b",
                "value": "2.0",
                "unit": "weeks",
                "population": "all",
                "endpoint": "duration",
                "follow_up_window": "na",
                "source_url_or_doi": "pmid:22222222",
            },
            # Unambiguous unit row for ref match
            {
                "parameter": "cost_ev",
                "value": "15.0",
                "unit": "USD",
                "population": "all",
                "endpoint": "cost",
                "follow_up_window": "annual",
                "source_url_or_doi": "https://doi.org/10.1000/cost.9",
            },
        ],
        {
            "parameters": [
                {"name": "p_by_param", "role": "calibrated", "lower": 0.1, "upper": 0.9, "evidence_ref": "eff_a"},
                {
                    "name": "p_by_ref_url",
                    "role": "operational_psa",
                    "lower": 5.0,
                    "upper": 30.0,
                    "evidence_ref": "10.1000/cost.9",
                },
                {
                    "name": "p_direct_pmid",
                    "role": "calibrated",
                    "lower": 1.0,
                    "upper": 10.0,
                    "unit": "days",
                    "evidence_ref": "PMID: 99887766",
                },
                {
                    "name": "p_ambig_unit",
                    "role": "calibrated",
                    "lower": 1.0,
                    "upper": 20.0,
                    "evidence_ref": "pmid:22222222",
                },
                {"name": "p_assumed", "role": "calibrated", "lower": 0.0, "upper": 1.0, "evidence_ref": "assumption"},
                {"name": "p_prose_ref", "role": "calibrated", "lower": 0.0, "upper": 1.0, "evidence_ref": "expert memory"},
                {"name": "p_unlinked", "role": "calibrated", "lower": 0.2, "upper": 0.8},
            ]
        },
        {
            "p_by_param": {"median": 0.77, "ci_low": 0.65, "ci_high": 0.88},
            "p_by_ref_url": {"median": 18.5, "ci_low": 14.0, "ci_high": 22.0},
            "p_direct_pmid": {"median": 4.2, "ci_low": 3.0, "ci_high": 5.5},
            "p_ambig_unit": {"median": 7.0, "ci_low": 5.0, "ci_high": 9.0},
            "p_assumed": {"median": 0.33, "ci_low": 0.2, "ci_high": 0.5},
            "p_prose_ref": {"median": 0.44, "ci_low": 0.3, "ci_high": 0.6},
            "p_unlinked": {"median": 0.55, "ci_low": 0.4, "ci_high": 0.7},
        },
    )

    eff_rows = [p for p in bib["parameters"] if p["name"] == "eff_a"]
    assert len(eff_rows) == 2
    assert {r["follow_up_window"] for r in eff_rows} == {"1_year", "3_years"}

    by_name = {p["name"]: p for p in bib["parameters"] if p["name"].startswith("p_")}
    # Posterior median NEVER overwritten by evidence row (0.77 != 0.40, 18.5 != 15.0)
    assert by_name["p_by_param"]["value"] == pytest.approx(0.77)
    assert by_name["p_by_param"]["source_doi"] == "10.1000/eff.1"
    assert by_name["p_by_param"]["unit"] == "proportion"

    assert by_name["p_by_ref_url"]["value"] == pytest.approx(18.5)
    assert by_name["p_by_ref_url"]["source_doi"] == "10.1000/cost.9"
    assert by_name["p_by_ref_url"]["unit"] == "USD"

    assert by_name["p_direct_pmid"]["source_pmid"] == "99887766"
    assert by_name["p_direct_pmid"]["unit"] == "days"

    # Ambiguous unit across multiple evidence rows sharing pmid:22222222 -> unit omitted, source attached
    assert by_name["p_ambig_unit"]["source_pmid"] == "22222222"
    assert "unit" not in by_name["p_ambig_unit"]

    # Unlinked / "assumption" / bare prose -> assumption: True, NO source/source_* keys
    for k in ("p_assumed", "p_prose_ref", "p_unlinked"):
        rec = by_name[k]
        assert rec.get("assumption") is True, k
        for sk in ("source", "source_doi", "source_pmid", "source_url"):
            assert sk not in rec, (k, sk)

    assert any(p.get("pmid") == "99887766" for p in bib["papers"])


# ---------------------------------------------------------------------------
# 6. Export-Time data_collected/manifest.json Backfill & Standalone Parity
# ---------------------------------------------------------------------------


def test_export_backfills_manifest_json_preserves_digest_refuses_symlinks_and_reproduces(tmp_path: Path) -> None:
    app_dir, state_dir, vault_dir = tmp_path / "bf_app", tmp_path / "bf_state", tmp_path / "bf_vault"
    e2e_obs = pd.DataFrame({
        "period": list(range(1, 11)),
        "cases": [100.0 + 10.0 * t for t in range(1, 11)],
    })

    def acq_fn(prompt: str, staging_dir: Path) -> Mapping[str, Any]:
        _write_stage1_staging(
            staging_dir,
            obs_df=e2e_obs,
            sources=[{"url": "https://example.org/legacy_series", "file": "observations.csv", "vintage_year": 2024}],
            extra_files={"literature_evidence.csv": _VALID_EV_CSV},
        )
        return {"rc": 0}

    spec_p = run_stage1_and_seal("Backfill study.", app_dir, state_dir, vault_dir, acquire_fn=acq_fn)
    from v3.v5_spec import load_v5_study_bundle
    from v3.v5_workflow import V5Workflow, V5WorkflowConfig, WorkflowState

    bundle = load_v5_study_bundle(spec_p, app_dir=app_dir, state_dir=state_dir, is_deep=True, timeout_s=60)
    res = V5Workflow(
        V5WorkflowConfig(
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
        ),
        builder_fn=lambda p, d, t: (_build_e2e_bundle(d, bad_posterior=False), {"ok": True})[1],
        critic_fn=lambda p, d, dg: [],
        publisher_fn=lambda p, d: (
            (d / "output" / "publication_brief.md").write_text("Verdict: {{R:decision:verdict}}\n", encoding="utf-8"),
            {"ok": True},
        )[1],
        policy=bundle.policy,
    ).run()
    assert res.final_state == WorkflowState.PUBLISHED

    # Remove Stage-1 manifest.json and delete vault_dir to simulate legacy staged bundle + zero vault access
    man_p = app_dir / "data_collected" / "manifest.json"
    man_p.unlink()
    shutil.rmtree(vault_dir)

    pre_digest = compute_bundle_digest(app_dir)
    exported = export_v5_to_dmb(app_dir, state_dir)
    assert exported["committed_digest"] == pre_digest
    assert exported["post_export_bundle_digest"] == pre_digest
    assert compute_bundle_digest(app_dir) == pre_digest
    assert man_p.is_file()

    bf_man = json.loads(man_p.read_text(encoding="utf-8"))
    ds_map = {d["filename"]: d for d in bf_man["datasets"]}
    assert ds_map["observations.csv"]["source_url"] == "https://example.org/legacy_series"
    assert ds_map["observations.csv"]["vintage_year"] == 2024
    assert ds_map["observations.csv"]["sha256"] == hashlib.sha256(
        (app_dir / "data_collected" / "observations.csv").read_bytes()
    ).hexdigest()
    assert ds_map["literature_evidence.csv"]["source_url"] == "https://doi.org/10.1000/test.eff.01"

    # Existing manifest.json is never overwritten by backfill
    man_p.write_text('{"schema_version": 2, "custom_marker": true, "datasets": []}\n', encoding="utf-8")
    assert backfill_stage1_data_manifest(app_dir, read_text_nofollow, write_text_atomic, published=True) is None
    assert json.loads(man_p.read_text(encoding="utf-8"))["custom_marker"] is True

    # Standalone reproduce.py without v3 on PYTHONPATH still succeeds and matches answer.json
    iso_out = tmp_path / "iso_out"
    iso_out.mkdir()
    env = {
        **os.environ,
        "PYTHONPATH": "",
        "DMB_OUT_DIR": str(iso_out),
        "DMB_DATA_DIR": str(app_dir / "data_collected"),
        "DMB_OFFLINE": "1",
    }
    proc = subprocess.run(
        [sys.executable, str(app_dir / "model" / "reproduce.py")],
        cwd=str(app_dir),
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert proc.returncode == 0, f"Standalone reproduce.py failed:\n{proc.stdout}\n{proc.stderr}"
    ans_exp = json.loads((app_dir / "output" / "answer.json").read_text(encoding="utf-8"))
    ans_rep = json.loads((iso_out / "answer.json").read_text(encoding="utf-8"))
    assert set(ans_rep["scalar_outputs"]) == set(ans_exp["scalar_outputs"])


def test_backfill_refuses_symlinks_and_tolerates_malformed_inputs_when_blocked(tmp_path: Path) -> None:
    decoy = tmp_path / "decoy.txt"
    decoy.write_text("{}", encoding="utf-8")

    # 1. Symlink refusal on manifest.json and visible CSVs (even on published=False)
    app_s = tmp_path / "sym_app"
    (app_s / "data_collected").mkdir(parents=True)
    (app_s / "data_collected" / "observations.csv").write_text("period,cases\n1,10\n", encoding="utf-8")
    (app_s / "data_collected" / "sources.json").write_text('{"sources":[{"url":"https://example.org/x"}]}', encoding="utf-8")
    (app_s / "data_collected" / "manifest.json").symlink_to(decoy)
    with pytest.raises(SchemaError, match="[Ss]ymlink"):
        backfill_stage1_data_manifest(app_s, read_text_nofollow, write_text_atomic, published=False)
    (app_s / "data_collected" / "manifest.json").unlink()

    (app_s / "data_collected" / "observations.csv").unlink()
    (app_s / "data_collected" / "observations.csv").symlink_to(decoy)
    with pytest.raises(SchemaError, match="[Ss]ymlink"):
        backfill_stage1_data_manifest(app_s, read_text_nofollow, write_text_atomic, published=False)

    # 2. Malformed sources.json tolerated on BLOCKED (published=False) via export_v5_to_dmb, rejected on published=True
    app_m, st_m = tmp_path / "mal_app", tmp_path / "mal_st"
    (app_m / "data_collected").mkdir(parents=True)
    (app_m / "output").mkdir(parents=True)
    st_m.mkdir(parents=True)
    (app_m / "data_collected" / "observations.csv").write_text("period,cases\n1,10\n", encoding="utf-8")
    (app_m / "data_collected" / "sources.json").write_text("{broken json", encoding="utf-8")
    (app_m / "output" / "host_decision.json").write_text(
        json.dumps({"final_state": "BLOCKED", "verdict": "WITHHELD", "committed_digest": "sha256:blk"}),
        encoding="utf-8",
    )
    with pytest.raises(SchemaError):
        backfill_stage1_data_manifest(app_m, read_text_nofollow, write_text_atomic, published=True)
    out_blk = export_v5_to_dmb(app_m, st_m)
    assert out_blk["verdict"] == "BLOCKED"
    assert (app_m / "data_collected" / "manifest.json").is_file()


# ---------------------------------------------------------------------------
# 7. Dual-Audit P0/P1/P2 Hardening Regressions (Repair Batches 1 & 2)
# ---------------------------------------------------------------------------


def test_audit_p0_underscore_prefixed_holdout_leaks_and_p2_missing_file_retry(tmp_path: Path) -> None:
    """[P0] drivers/total_614828.csv & eff_428601 caught pre-seal; [P2] missing file retries without staging purge."""
    obs_df = pd.DataFrame({
        "period": list(range(2016, 2026)),
        "cases": [100.0 + 10.0 * i for i in range(8)] + [614828.0, 428601.0],
    })
    drv_df = pd.DataFrame({"period": list(range(2016, 2026)), "x": [1.0] * 10})

    # [P0] Underscore-prefixed driver filename in sources.json `file` & manifest.json caught before vault
    stg1, app1, st1, v1 = tmp_path / "u_s1", tmp_path / "u_a1", tmp_path / "u_st1", tmp_path / "u_v1"
    _write_stage1_staging(
        stg1,
        obs_df=obs_df,
        sources={
            "sources": [
                {"url": "https://example.org/obs", "file": "observations.csv"},
                {"url": "https://example.org/drv", "file": "drivers/total_614828.csv"},
            ]
        },
        drivers={"total_614828": drv_df},
        extra_files={"literature_evidence.csv": _VALID_EV_CSV},
    )
    with pytest.raises(SchemaError, match="holdout leak"):
        seal_stage1_acquisition(stg1, app1, st1, v1, require_evidence=True)
    assert not (v1 / "holdout.csv").exists()

    # [P0] Underscore-prefixed holdout number in literature_evidence.csv text caught before vault
    stg2, app2, st2, v2 = tmp_path / "u_s2", tmp_path / "u_a2", tmp_path / "u_st2", tmp_path / "u_v2"
    _write_stage1_staging(
        stg2,
        obs_df=obs_df,
        sources=_bound_sources(),
        extra_files={
            "literature_evidence.csv": (
                "parameter,value,low,high,unit,population,endpoint,follow_up_window,source_url_or_doi\n"
                "eff_428601,0.5,,,proportion,all,total,2024,https://doi.org/10.1000/a\n"
            )
        },
    )
    with pytest.raises(SchemaError, match="literature_evidence.csv"):
        seal_stage1_acquisition(stg2, app2, st2, v2, require_evidence=True)
    assert not (v2 / "holdout.csv").exists()

    # [P2] Missing bound file on attempt 0 recovers on attempt 1 without triggering security purge ("outside" absent)
    app3, st3, v3 = tmp_path / "m_a3", tmp_path / "m_st3", tmp_path / "m_v3"
    seen_p: list[str] = []
    saw_preserved = False

    def acq_missing_drv_then_fix(prompt: str, staging_dir: Path) -> Mapping[str, Any]:
        nonlocal saw_preserved
        seen_p.append(prompt)
        if len(seen_p) == 1:
            _write_stage1_staging(
                staging_dir,
                obs_df=obs_df,
                sources=_bound_sources({"url": "https://example.org/d", "file": "drivers/missing_drv.csv"}),
                extra_files={
                    "literature_evidence.csv": _VALID_EV_CSV,
                    "notes_preserved.txt": "keep_me_across_retry",
                },
            )
        else:
            saw_preserved = (staging_dir / "data_collected" / "notes_preserved.txt").is_file()
            _write_stage1_staging(
                staging_dir,
                obs_df=obs_df,
                sources=_bound_sources({"url": "https://example.org/d", "file": "drivers/missing_drv.csv"}),
                drivers={"missing_drv": drv_df},
                extra_files={"literature_evidence.csv": _VALID_EV_CSV},
            )
        return {"rc": 0}

    spec3 = run_stage1_and_seal("Retry missing file", app3, st3, v3, acquire_fn=acq_missing_drv_then_fix)
    assert spec3.is_file() and len(seen_p) == 2 and saw_preserved is True
    assert "outside" not in seen_p[1].lower() and "missing" in seen_p[1].lower()


def test_audit_p1_p2_small_rate_bounds_ports_dns_empty_file_and_blocked_conflicts(tmp_path: Path) -> None:
    """[P1] small-rate inverted bounds & empty/null 'file'; [P2] invalid port/DNS; [P1/P2] BLOCKED conflict."""
    # [P1] Small-rate inverted bounds rejected by validate_literature_evidence
    for idx, row in enumerate((
        "tiny_inv,1e-13,3e-13,2e-13,per_day,all,onset,1y,https://doi.org/10.1000/a",
        "tiny_lo,1e-15,2e-15,,per_day,all,onset,1y,https://doi.org/10.1000/a",
    )):
        p_csv = tmp_path / f"tiny_bad_{idx}.csv"
        p_csv.write_text(
            "parameter,value,low,high,unit,population,endpoint,follow_up_window,source_url_or_doi\n" + row + "\n",
            encoding="utf-8",
        )
        with pytest.raises(SchemaError):
            validate_literature_evidence(p_csv, required=True)

    # [P2] Invalid port :99999 and malformed DNS labels rejected by is_valid_evidence_ref
    for bad_u in (
        "https://example.org:99999/path",
        "https://example.org:0/path",
        "https://-bad.example.org/path",
        "https://example..org/path",
        "https://example.org/a bad",
    ):
        assert is_valid_evidence_ref(bad_u) is False, bad_u

    # [P1] Empty/null "file": "" or "file": None does NOT re-enable legacy default_url fallback
    for empty_val in ("", None):
        man = build_stage1_data_manifest(
            [("observations.csv", "sha256:aa", "obs")],
            {"sources": [{"url": "https://example.org/obs", "file": empty_val}]},
        )
        assert "source_url" not in man
        assert "source_url" not in man["datasets"][0]

    # [P1/P2] BLOCKED (published=False) export_v5_to_dmb tolerates conflicting URLs while still refusing symlinks
    app_c, st_c = tmp_path / "blk_conf_app", tmp_path / "blk_conf_st"
    (app_c / "data_collected").mkdir(parents=True)
    (app_c / "output").mkdir(parents=True)
    st_c.mkdir(parents=True)
    (app_c / "data_collected" / "observations.csv").write_text("period,cases\n1,10\n", encoding="utf-8")
    (app_c / "data_collected" / "sources.json").write_text(
        json.dumps({
            "sources": [
                {"url": "https://a.example.org/1", "file": "observations.csv"},
                {"url": "https://b.example.org/2", "file": "observations.csv"},
            ]
        }),
        encoding="utf-8",
    )
    (app_c / "output" / "host_decision.json").write_text(
        json.dumps({"final_state": "BLOCKED", "verdict": "WITHHELD", "committed_digest": "sha256:blk"}),
        encoding="utf-8",
    )
    # [P1/P2] Multi-URL dataset backfill succeeds cleanly while symlink protection still refuses symlinks
    bf_res = backfill_stage1_data_manifest(app_c, read_text_nofollow, write_text_atomic, published=True)
    assert bf_res is not None
    out_c = export_v5_to_dmb(app_c, st_c)
    assert out_c["verdict"] == "BLOCKED"
    (app_c / "data_collected" / "manifest.json").unlink()

    decoy = tmp_path / "decoy_blk.txt"
    decoy.write_text("x", encoding="utf-8")
    (app_c / "data_collected" / "manifest.json").symlink_to(decoy)
    with pytest.raises(SchemaError, match="[Ss]ymlink"):
        export_v5_to_dmb(app_c, st_c)


def test_audit_p1_p2_bibliography_same_name_posterior_equiv_doi_and_prose_refs() -> None:
    """[P1] same-name posterior preserved; equivalent DOI conflict omits unit; [P1/P2] prose/space URLs -> assumption."""
    bib = build_dmb_bibliography(
        {"sources": []},
        [
            {
                "parameter": "eff_a",
                "value": "0.40",
                "unit": "proportion",
                "population": "all",
                "endpoint": "inc",
                "follow_up_window": "1y",
                "source_url_or_doi": "https://doi.org/10.1000/eff.1",
            },
            {
                "parameter": "eff_b",
                "value": "0.35",
                "unit": "proportion",
                "population": "all",
                "endpoint": "inc",
                "follow_up_window": "1y",
                "source_url_or_doi": "https://doi.org/10.1000/eff.2",
            },
            {
                "parameter": "doi_u1",
                "value": "10.0",
                "unit": "days",
                "population": "all",
                "endpoint": "dur",
                "follow_up_window": "na",
                "source_url_or_doi": "10.1000/x",
            },
            {
                "parameter": "doi_u2",
                "value": "2.0",
                "unit": "weeks",
                "population": "all",
                "endpoint": "dur",
                "follow_up_window": "na",
                "source_url_or_doi": "https://doi.org/10.1000/x",
            },
        ],
        {
            "parameters": [
                {"name": "eff_a", "role": "calibrated", "lower": 0.1, "upper": 0.9, "evidence_ref": "eff_a"},
                {"name": "eff_b", "role": "calibrated", "lower": 0.1, "upper": 0.9},
                {"name": "p_eq_doi", "role": "calibrated", "lower": 1.0, "upper": 20.0, "evidence_ref": "doi:10.1000/x"},
                {"name": "p_bad_url", "role": "calibrated", "lower": 0.0, "upper": 1.0, "evidence_ref": "https://example.org/a bad"},
                {"name": "p_see_pmid", "role": "calibrated", "lower": 0.0, "upper": 1.0, "evidence_ref": "See PMID 999999"},
                {"name": "p_see_doi", "role": "calibrated", "lower": 0.0, "upper": 1.0, "evidence_ref": "See 10.1000/foo"},
            ]
        },
        {
            "eff_a": {"median": 0.77, "ci_low": 0.65, "ci_high": 0.88},
            "eff_b": {"median": 0.66, "ci_low": 0.55, "ci_high": 0.75},
            "p_eq_doi": {"median": 5.5, "ci_low": 4.0, "ci_high": 7.0},
            "p_bad_url": {"median": 0.25, "ci_low": 0.1, "ci_high": 0.4},
            "p_see_pmid": {"median": 0.30, "ci_low": 0.1, "ci_high": 0.5},
            "p_see_doi": {"median": 0.45, "ci_low": 0.2, "ci_high": 0.7},
        },
    )
    by_n = {p["name"]: p for p in bib["parameters"]}
    assert [p["name"] for p in bib["parameters"]].count("eff_a") == 1
    assert [p["name"] for p in bib["parameters"]].count("eff_b") == 1
    assert by_n["eff_a"]["value"] == pytest.approx(0.77)
    assert by_n["eff_a"]["ci_low"] == pytest.approx(0.65)
    assert by_n["eff_a"]["ci_high"] == pytest.approx(0.88)
    assert by_n["eff_a"]["source_doi"] == "10.1000/eff.1"
    assert by_n["eff_b"]["value"] == pytest.approx(0.66)
    assert by_n["eff_b"]["assumption"] is True
    assert "source_doi" not in by_n["eff_b"] and "source" not in by_n["eff_b"]

    # Equivalent DOI spellings with conflicting units -> ambiguous unit omitted, DOI still attached
    assert by_n["p_eq_doi"]["source_doi"] == "10.1000/x"
    assert "unit" not in by_n["p_eq_doi"]

    # Space-containing URL and prose-embedded PMID/DOI on ManifestV2.parameters -> assumption: True, no source_*
    for k in ("p_bad_url", "p_see_pmid", "p_see_doi"):
        rec = by_n[k]
        assert rec.get("assumption") is True, k
        for sk in ("source", "source_doi", "source_pmid", "source_url"):
            assert sk not in rec, (k, sk)


def test_stage1_cross_calendar_monthly_driver_with_int_year_obs_end_to_end(tmp_path: Path) -> None:
    """Annual int-year observations seal, slice, quarantine, and repro cleanly with monthly iso:M drivers."""
    from v3.host_data import HostData
    from v3.lib.sprint_coordinator import quarantine_rolling_data, restore_quarantined_data
    from v3.lib.v5_audit_helpers import render_host_reproduce_source

    months = [f"{y}-{m:02d}" for y in range(2015, 2025) for m in (1, 6, 12)]
    drv_m = pd.DataFrame({"period": months, "env_index": [10.0 + 0.1 * i for i in range(len(months))]})
    stg, app, st, v = tmp_path / "stg", tmp_path / "app", tmp_path / "st", tmp_path / "v"
    _write_stage1_staging(
        stg,
        obs_df=_OBS_10,
        sources=[
            {"url": "https://example.org/obs", "file": "observations.csv", "vintage_year": 2024},
            {"url": "https://example.org/env", "file": "drivers/monthly_env.csv", "vintage_year": 2024},
        ],
        drivers={"monthly_env": drv_m},
        extra_files={"literature_evidence.csv": _VALID_EV_CSV},
    )
    seal_stage1_acquisition(stg, app, st, v, holdout_periods=2, rolling_periods=2, require_evidence=True)

    # Holdout origin is 2022 -> frozen driver keeps <= 2022-12 and scrubs 2023+/2024+
    vis_drv = pd.read_csv(app / "data_collected" / "drivers" / "monthly_env.csv")
    vis_periods = vis_drv["period"].tolist()
    assert "2022-12" in vis_periods
    assert all(not p.startswith(("2023-", "2024-")) for p in vis_periods)

    # HostData.slice_for_origin(2020) slices monthly driver strictly to <= 2020-12
    vis_obs = pd.read_csv(app / "data_collected" / "observations.csv")
    sliced = HostData(vis_obs, {"monthly_env": vis_drv}, driver_mode="frozen_at_origin").slice_for_origin(2020)
    s_periods = sliced.exogenous_drivers["monthly_env"]["period"].tolist()
    assert "2020-12" in s_periods and "2021-01" not in s_periods

    # Standalone reproduce.py _SimpleHostData matches HostData.slice_for_origin identically
    repro_src = render_host_reproduce_source(True)
    ns: dict[str, Any] = {"__file__": str(tmp_path / "model" / "reproduce.py"), "__name__": "repro_mod"}
    exec(compile(repro_src, "reproduce.py", "exec"), ns)
    repro_sliced = ns["_SimpleHostData"](vis_obs, {"monthly_env": vis_drv}).slice_for_origin(2020)
    assert repro_sliced.exogenous_drivers["monthly_env"]["period"].tolist() == s_periods

    # Quarantine hides > 2020-12 in auxiliary monthly CSV inside data_collected/ and restores bit-for-bit
    aux_p = app / "data_collected" / "aux_monthly.csv"
    aux_bytes = vis_drv.to_csv(index=False).encode("utf-8")
    aux_p.write_bytes(aux_bytes)
    q_rec = quarantine_rolling_data(app, st / "q", train_origin=2020, obs_visible_names=("observations.csv",))
    q_aux = pd.read_csv(aux_p)["period"].tolist()
    assert "2020-12" in q_aux and "2021-01" not in q_aux
    restore_quarantined_data(app, st / "q", q_rec)
    assert aux_p.read_bytes() == aux_bytes


def test_cross_calendar_reverse_leak_and_non_year_int_rejected(tmp_path: Path) -> None:
    """Reverse iso:M vs int-year drops partial future year; synthetic ticks still reject; #597 catches monthly leak."""
    from v3.host_data import HostData
    from v3.lib.v5_audit_helpers import scan_visible_for_holdout_leak

    # Reverse: monthly origin "2021-06" drops int year 2021 (end 2021-12-31 > 2021-06-30) -> zero leakage
    m_obs = pd.DataFrame({"period": ["2020-01", "2020-06", "2021-01", "2021-06", "2021-12"], "cases": [10.0] * 5})
    y_drv = pd.DataFrame({"period": [2019, 2020, 2021, 2022], "cov": [0.1, 0.2, 0.3, 0.4]})
    s = HostData(m_obs, {"annual_cov": y_drv}, driver_mode="frozen_at_origin").slice_for_origin("2021-06")
    assert s.exogenous_drivers["annual_cov"]["period"].tolist() == [2019, 2020]

    # Standalone reproduce.py matches reverse slicing AND rejects incompatible float driver (no fail-open!)
    from v3.lib.v5_audit_helpers import render_host_reproduce_source

    ns: dict[str, Any] = {"__file__": str(tmp_path / "model" / "reproduce.py"), "__name__": "repro_mod"}
    exec(compile(render_host_reproduce_source(True), "reproduce.py", "exec"), ns)
    rs = ns["_SimpleHostData"](m_obs, {"annual_cov": y_drv}).slice_for_origin("2021-06")
    assert rs.exogenous_drivers["annual_cov"]["period"].tolist() == [2019, 2020]
    float_drv = pd.DataFrame({"period": [2025.0], "x": [1.0]})
    with pytest.raises(ValueError, match="Incompatible period kind"):
        ns["_SimpleHostData"](m_obs, {"bad": float_drv}).slice_for_origin("2021-06")

    # Non-year synthetic int ticks (1..10 and 1000..1200) vs iso:M driver MUST still fail closed
    tick_obs = pd.DataFrame({"period": list(range(1, 11)), "cases": [10.0] * 10})
    bad_drv = pd.DataFrame({"period": ["2020-01", "2020-02"], "x": [1.0, 2.0]})
    with pytest.raises(SchemaError, match="period kind"):
        HostData(tick_obs, {"bad": bad_drv}, driver_mode="frozen_at_origin").slice_for_origin(5)
    with pytest.raises(SchemaError, match="period kind"):
        HostData(pd.DataFrame({"period": [1000, 1001], "cases": [1.0, 2.0]}), {"bad": bad_drv}).slice_for_origin(1001)

    # Observations themselves still forbid cross-kind mismatch against origin
    with pytest.raises(SchemaError, match="period kind"):
        HostData(m_obs).slice_for_origin(2021)

    # #597 leak scan: forward (monthly driver vs int holdout) AND reverse (annual int+float driver vs monthly holdout)
    hold_df = pd.DataFrame({"period": [2023, 2024], "cases": [731942.0, 682114.0]})
    vis_df = pd.DataFrame({"period": [2020, 2021, 2022], "cases": [100.0, 110.0, 120.0]})
    clean_drv = pd.DataFrame({"period": ["2022-06", "2023-06", "2024-06"], "rain": [55.0, 62.0, 48.0]})
    scan_visible_for_holdout_leak(hold_df, vis_df, ("cases",), {}, {"rain": clean_drv}, 2022)
    leaky_drv = pd.DataFrame({"period": ["2022-06", "2023-06", "2024-06"], "proxy": [55.0, 731942.0, 682114.0]})
    with pytest.raises(SchemaError, match="holdout"):
        scan_visible_for_holdout_leak(hold_df, vis_df, ("cases",), {}, {"proxy": leaky_drv}, 2022)

    # Reverse #597: annual int driver with float covariates vs monthly holdout (must not crash on float promo & must catch leak!)
    import datetime as _dt

    m_hold = pd.DataFrame({"period": ["2023-12", "2024-12"], "stratum": ["A", "A"], "cases": [731942.0, 682114.0]})
    m_vis = pd.DataFrame({"period": ["2021-12", "2022-12"], "stratum": ["A", "A"], "cases": [100.0, 110.0]})
    y_clean = pd.DataFrame({"period": [2022, 2023, 2024], "stratum": ["A", "A", "A"], "cov": [0.5, 0.6, 0.7]})
    scan_visible_for_holdout_leak(m_hold, m_vis, ("cases",), {}, {"cov": y_clean}, _dt.date(2022, 12, 31))
    y_leaky = pd.DataFrame({"period": [2022, 2023, 2024], "stratum": ["A", "A", "A"], "proxy": [1.5, 731942.0, 682114.0]})
    with pytest.raises(SchemaError, match="holdout"):
        scan_visible_for_holdout_leak(m_hold, m_vis, ("cases",), {}, {"proxy": y_leaky}, _dt.date(2022, 12, 31))

    assert "plain string IDs" in STAGE1_ACQUISITION_PROMPT
    assert len(STAGE1_ACQUISITION_PROMPT.encode("utf-8")) <= 2500


def test_v535_test_file_self_checks_py310_ast_and_line_width() -> None:
    src = Path(__file__).read_text(encoding="utf-8")
    ast.parse(src, filename=Path(__file__).name, feature_version=(3, 10))
    for idx, line in enumerate(src.splitlines(), 1):
        assert len(line) <= 140, f"Line {idx} exceeds 140 chars ({len(line)})"
