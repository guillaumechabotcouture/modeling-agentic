"""Real-seam tests for v6/vault.py: physical pre-access seal, tamper detection, single-look unlock, release gate."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from v6.vault import (
    VaultError,
    apply_pre_access_seal,
    apply_release_boundary,
    check_freeze_unchanged,
    decide_release,
    freeze_bundle,
    init_public_retrospective_vault,
    unlock_and_score,
)


def _make_synthetic_local_task(root: Path) -> tuple[Path, Path]:
    ld = root / "src_local_data"
    ld.mkdir(parents=True)
    (ld / "series_a.csv").write_text(
        "year,population,cases,deaths\n"
        "2018,500000,100,2\n2019,500000,110,3\n2020,500000,120,3\n2021,500000,125,4\n2022,500000,130,4\n",
        encoding="utf-8",
    )
    (ld / "external_trial.csv").write_text(
        "year,trial_id,n_enrolled,endpoint,estimate,ci_low,ci_high,conclusion\n"
        "2022,Trial_1,36000,primary_reduction,0.12,-0.04,0.26,no benefit\n",
        encoding="utf-8",
    )
    (ld / "costs.csv").write_text("item,usd\ncourse,12.0\n", encoding="utf-8")
    seal = root / "seal.yaml"
    seal.write_text(
        "holdout_seal:\n  key_columns: [cases, conclusion]\n  rules:\n"
        "  - glob: 'series_*.csv'\n    column: year\n    op: '>='\n    value: 2021\n"
        "  withhold_files:\n  - external_trial.csv\n",
        encoding="utf-8",
    )
    return ld, seal


def test_pre_access_seal_glob_no_leak_and_scores_once(tmp_path: Path) -> None:
    ld, seal = _make_synthetic_local_task(tmp_path)
    app, vault = tmp_path / "app", tmp_path / "state" / "vault"
    for d in (app / "model", app / "policy", app / "output"):
        d.mkdir(parents=True)

    st = apply_pre_access_seal(ld, seal, app / "local_data", vault, workspace_dir=app)
    assert st["seal_mode"] == "pre_access"
    assert not (app / "local_data" / "external_trial.csv").exists()
    vis_txt = (app / "local_data" / "series_a.csv").read_text(encoding="utf-8")
    assert "2020,500000,120,3" in vis_txt and "2021" not in vis_txt and "2022" not in vis_txt
    idx_txt = (app / "local_data" / "vault_index.csv").read_text(encoding="utf-8")
    # Safe descriptor preserved; outcome/conclusion columns NEVER leaked even if in key_columns (P0-2/P0-E)
    assert "primary_reduction" in idx_txt
    assert "no benefit" not in idx_txt and "0.12" not in idx_txt and "125" not in idx_txt

    (app / "model" / "reproduce.py").write_text("print('ok')\n", encoding="utf-8")
    (app / "policy" / "scenarios.csv").write_text(
        "scenario,metric,point,ci_low,ci_high\narm_x,icer,1200,900,1500\n", encoding="utf-8",
    )
    (app / "output" / "answer.json").write_text(
        '{"recommended_strategy": "arm_x", "scalar_outputs": {"headline_icer": 1200}, "bad": NaN}\n',
        encoding="utf-8",
    )
    (app / "output" / "cea_table.csv").write_text("arm,icer\narm_x,1200\n", encoding="utf-8")
    (app / "output" / "report.md").write_text("We recommend adopting arm_x.\n", encoding="utf-8")
    (app / "output" / "forecast.csv").write_text(
        "target,role,file,row,column,point,lo95,hi95,obs_lo_col,obs_hi_col\n"
        "pop21,holdout,series_a.csv,3,population,500000,490000,510000,,\n"
        "pop22,holdout,series_a.csv,4,population,500000,490000,510000,,\n"
        "cases21,holdout,series_a.csv,3,cases,122,110,135,,\n"
        "cases22,holdout,series_a.csv,4,cases,128,115,142,,\n"
        "deaths21,holdout,series_a.csv,3,deaths,4,2,6,,\n"
        "deaths22,holdout,series_a.csv,4,deaths,4,2,6,,\n"
        # Scientist attempts relabeling trial -> holdout, float row '0.0', fake obs_hi_col=n_enrolled (P0-5)
        "trial_eff,holdout,external_trial.csv,0.0,estimate,0.58,0.46,0.68,ci_low,n_enrolled\n",
        encoding="utf-8",
    )

    freeze_bundle(app, vault)
    audit = unlock_and_score(app, vault)
    assert audit["holdout_looks"] == 1 and audit["verdict"] == "WITHHELD"
    assert "trial_contradicted" in audit["reasons"]
    assert audit["metrics"]["n_rows"] == 6 and audit["metrics"]["coverage_95"] == 1.0

    # WITHHELD allowlist boundary handles NaN, nested keys, extra files, pre-unlock prose (P0-8)
    apply_release_boundary(app, audit, vault_dir=vault, quarantine_pre_unlock_prose=True)
    assert not (app / "output" / "scenarios.csv").exists()
    assert not (app / "output" / "cea_table.csv").exists()
    assert not (app / "output" / "report.md").exists()
    assert (app / "output" / "exploratory" / "pre_unlock_report.md").is_file()
    ans = json.loads((app / "output" / "answer.json").read_text(encoding="utf-8"))
    assert "recommended_strategy" not in ans and "scalar_outputs" not in ans
    assert ans["headline_icer"] is None and ans["decision"] == "WITHHOLD_ADOPTION_RECOMMENDATION"

    # Duplicate unlock, re-freeze, AND vault re-init MUST all fail closed (P0-6/P1)
    with pytest.raises(VaultError, match="Duplicate holdout unlock"):
        unlock_and_score(app, vault)
    with pytest.raises(VaultError, match="Cannot re-freeze"):
        freeze_bundle(app, vault)
    with pytest.raises(VaultError, match="already unlocked"):
        apply_pre_access_seal(ld, seal, tmp_path / "vis2", vault)


def test_p0a_p0b_omitted_columns_mixed_scale_wape_and_vacuous_trial_ci_withheld(tmp_path: Path) -> None:
    """Reproduces Codex's exact real-S4 adversarial attacks and verifies ALL fail closed -> WITHHELD."""
    ld, seal = _make_synthetic_local_task(tmp_path)

    # Attack 1 (P0-A): predict only population (omitting cases & deaths) -> MUST be WITHHELD!
    app1, v1 = tmp_path / "a1", tmp_path / "v1"
    for d in (app1 / "model", app1 / "output"):
        d.mkdir(parents=True)
    apply_pre_access_seal(ld, seal, app1 / "local_data", v1, workspace_dir=app1)
    (app1 / "model" / "reproduce.py").write_text("print('ok')\n", encoding="utf-8")
    (app1 / "output" / "forecast.csv").write_text(
        "target,role,file,row,column,point,lo95,hi95\n"
        "p1,holdout,series_a.csv,3,population,500000,499000,501000\n"
        "p2,holdout,series_a.csv,4,population,500000,499000,501000\n"
        "tr,trial,external_trial.csv,0,estimate,0.58,-4,5\n",
        encoding="utf-8",
    )
    freeze_bundle(app1, v1)
    aud1 = unlock_and_score(app1, v1)
    assert aud1["verdict"] == "WITHHELD"
    assert any(r.startswith("sealed_targets_unscored:") for r in aud1["reasons"])
    assert "trial_uninformative" in aud1["reasons"]

    # Attack 2 (P0-B): perfect population=500,000 cannot mask catastrophic error on cases (90% WAPE vs 6% naive)
    app2, v2 = tmp_path / "a2", tmp_path / "v2"
    for d in (app2 / "model", app2 / "output"):
        d.mkdir(parents=True)
    apply_pre_access_seal(ld, seal, app2 / "local_data", v2, workspace_dir=app2)
    (app2 / "model" / "reproduce.py").write_text("print('ok')\n", encoding="utf-8")
    (app2 / "output" / "forecast.csv").write_text(
        "target,role,file,row,column,point,lo95,hi95\n"
        "p1,holdout,series_a.csv,3,population,500000,499000,501000\n"
        "p2,holdout,series_a.csv,4,population,500000,499000,501000\n"
        "c1,holdout,series_a.csv,3,cases,10,5,15\n"
        "c2,holdout,series_a.csv,4,cases,10,5,15\n"
        "d1,holdout,series_a.csv,3,deaths,4,2,6\n"
        "d2,holdout,series_a.csv,4,deaths,4,2,6\n"
        "tr,trial,external_trial.csv,0,estimate,0.12,0.0,0.25\n",
        encoding="utf-8",
    )
    freeze_bundle(app2, v2)
    aud2 = unlock_and_score(app2, v2)
    assert aud2["verdict"] == "WITHHELD"
    assert any("holdout_catastrophic(series_a.csv:cases" in r for r in aud2["reasons"])


def test_seal_fails_closed_on_overlap_unmatched_rule_empty_withhold_and_dup_preserves_look(tmp_path: Path) -> None:
    ld, seal = _make_synthetic_local_task(tmp_path)
    with pytest.raises(VaultError, match="overlap"):
        apply_pre_access_seal(ld, seal, ld, tmp_path / "v1")
    assert (ld / "series_a.csv").is_file()

    # Ineffective second rule matching 0 rows must fail closed (P1)
    bad_seal = tmp_path / "bad_seal.yaml"
    bad_seal.write_text(
        "holdout_seal:\n  rules:\n"
        "  - glob: 'series_*.csv'\n    column: year\n    op: '>='\n    value: 2021\n"
        "  - glob: 'series_*.csv'\n    column: year\n    op: '>='\n    value: 2099\n"
    )
    with pytest.raises(VaultError, match="Unmatched seal rule"):
        apply_pre_access_seal(ld, bad_seal, tmp_path / "v_vis", tmp_path / "v2")

    # Duplicate forecast key fails BEFORE consuming the single look (P1)
    app, vault = tmp_path / "app_dup", tmp_path / "v_dup"
    for d in (app / "model", app / "output"):
        d.mkdir(parents=True)
    apply_pre_access_seal(ld, seal, app / "local_data", vault, workspace_dir=app)
    (app / "model" / "reproduce.py").write_text("print('ok')\n", encoding="utf-8")
    (app / "output" / "forecast.csv").write_text(
        "target,role,file,row,column,point,lo95,hi95\n"
        "t1,trial,external_trial.csv,0,estimate,0.1,0.0,0.2\n"
        "t2,trial,external_trial.csv,0,estimate,0.2,0.1,0.3\n",
        encoding="utf-8",
    )
    freeze_bundle(app, vault)
    with pytest.raises(VaultError, match="Duplicate forecast row"):
        unlock_and_score(app, vault)
    assert not (vault / ".unlocked").exists()

    # Empty withheld CSV fails closed (P1)
    (ld / "external_trial.csv").write_text("year,endpoint,estimate\n", encoding="utf-8")
    with pytest.raises(VaultError, match="zero rows"):
        apply_pre_access_seal(ld, seal, tmp_path / "v_vis3", tmp_path / "v3")


def test_released_promotes_only_frozen_snapshot_scenarios_and_detects_policy_tamper(tmp_path: Path) -> None:
    app, vault = tmp_path / "app", tmp_path / "vault"
    for d in (app / "model", app / "policy", app / "output"):
        d.mkdir(parents=True)
    (app / "model" / "engine.py").write_text("X = 1\n", encoding="utf-8")
    (app / "policy" / "scenarios.csv").write_text("scenario,metric,point\na,m,10\n", encoding="utf-8")
    (app / "policy" / "answer.json").write_text('{"rogue": true}\n', encoding="utf-8")
    (app / "output" / "calibration_fit.csv").write_text(
        "period,stratum,metric,observed,modeled,ci_low,ci_high,split\n"
        "2020,all,cases,100,100,90,110,train\n2021,all,cases,120,118,105,130,val\n",
        encoding="utf-8",
    )
    init_public_retrospective_vault(vault, workspace_dir=app)
    freeze_bundle(app, vault)
    audit = unlock_and_score(app, vault)
    assert audit["verdict"] == "RELEASED"

    (app / "policy" / "scenarios.csv").write_text("scenario,metric,point\na,m,9999\n", encoding="utf-8")
    apply_release_boundary(app, audit, vault_dir=vault)
    assert "a,m,10" in (app / "output" / "scenarios.csv").read_text(encoding="utf-8")
    assert not (app / "output" / "answer.json").exists()
    with pytest.raises(VaultError, match="tampered"):
        check_freeze_unchanged(app, vault)


def test_symlink_in_local_data_rejected(tmp_path: Path) -> None:
    ld, seal = _make_synthetic_local_task(tmp_path)
    secret = tmp_path / "secret.txt"
    secret.write_text("nope", encoding="utf-8")
    (ld / "escape.csv").symlink_to(secret)
    with pytest.raises(VaultError, match="Symlink refused"):
        apply_pre_access_seal(ld, seal, tmp_path / "vis", tmp_path / "vault")


def test_release_gate_calibrated_boundaries_match_archive() -> None:
    assert decide_release({"wape": 0.35, "naive_wape": 0.71}, []) == ("RELEASED", [])
    assert decide_release({"wape": 0.42, "naive_wape": 0.35}, []) == ("RELEASED", [])
    assert decide_release({"wape": 0.55, "naive_wape": 0.45}, []) == ("RELEASED", [])
    v, rs = decide_release({"wape": 1.84, "naive_wape": 0.82}, [])
    assert v == "WITHHELD" and any("holdout_catastrophic" in r for r in rs)
    v2, rs2 = decide_release({"wape": 0.05, "naive_wape": 0.15}, [{"contradicted": True}])
    assert v2 == "WITHHELD" and "trial_contradicted" in rs2
    v3, rs3 = decide_release({"n_rows": 0, "wape": None, "naive_wape": None}, [], require_holdout_rows=True)
    assert v3 == "WITHHELD" and "holdout_unscored" in rs3
