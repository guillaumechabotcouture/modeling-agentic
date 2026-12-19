"""Regression tests for Issue #570: SURROGATE_FIDELITY & rejected_hypotheses / zero-weight handling."""
from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Any

from v3._verifier.calibration import _audit_surrogate_entries, check_calibration_and_holdout


def _write_minimal_cal_workspace(app: Path, cal_doc: dict[str, Any], sidecar_doc: dict[str, Any] | None = None) -> None:
    out = app / "output"
    out.mkdir(parents=True, exist_ok=True)
    (out / "calibration_fit.csv").write_text(
        "split,metric,stratum,period,observed,modeled,ci_low,ci_high\n"
        "train,cases,all,2018,100,99,88,112\n"
        "train,cases,all,2019,110,111,98,125\n"
        "rolling_origin,cases,all,2020,120,118,104,132\n",
        encoding="utf-8",
    )
    (out / "calibration.json").write_text(json.dumps(cal_doc), encoding="utf-8")
    if sidecar_doc is not None:
        (out / "posterior_diagnostics.json").write_text(json.dumps(sidecar_doc), encoding="utf-8")


def _ok_surrogate_audit() -> dict[str, Any]:
    return {
        "n_verified": 120,
        "fidelity_status": "verified_ok",
        "true_blowup_pct": 0.0,
        "independent_fresh_seed": True,
    }


def _failed_surrogate_audit() -> dict[str, Any]:
    return {
        "n_verified": 120,
        "fidelity_status": "verified_failed",
        "true_blowup_pct": 87.5,
        "surrogate_warning": "fresh-seed simulator replay collapsed",
        "independent_fresh_seed": True,
    }


def _base_cal_with_h1() -> dict[str, Any]:
    return {
        "sampler": {"method": "surrogate_smc", "ess": 520.0, "rhat_max": 1.01, "surrogate_audit": _ok_surrogate_audit()},
        "ensemble_stacking": {
            "weights": {"H1": 1.0, "H2": 0.0},
            "regularized_weights": {"H1": 0.6804, "H2": 0.3196},
            "ensemble_mode": "single_model_after_selection",
        },
        "hypotheses": {
            "H1": {
                "ess": 520.0,
                "rhat_max": 1.01,
                "surrogate_approximation": True,
                "surrogate_audit": _ok_surrogate_audit(),
            },
        },
    }


def test_issue570_rejected_zero_weight_h2_does_not_fail_surrogate_fidelity_or_tail() -> None:
    """Exact Polio #570 shape: zero-weight rejected_hypotheses.H2 with diagnostic regularized_weights must pass."""
    cal = _base_cal_with_h1()
    cal["rejected_hypotheses"] = {
        "H2": {
            "status": "rejected",
            "ess": 12.0,
            "rhat_max": 2.4,
            "posterior_predictive": {"cases": {"mean": 1e6, "median": 20.0}},
            "fit_diagnostics": {
                "full_train": {"surrogate_approximation": True, "surrogate_audit": _failed_surrogate_audit()},
                "fold1": {"surrogate_approximation": True, "surrogate_audit": _failed_surrogate_audit()},
            },
        }
    }
    sidecar = {
        "hypotheses": {
            "H1": {"ess": 520.0, "rhat_max": 1.01},
            "H2": {"ess": 12.0, "rhat_max": 2.4},
        }
    }
    with tempfile.TemporaryDirectory() as td:
        app = Path(td)
        _write_minimal_cal_workspace(app, cal, sidecar_doc=sidecar)
        hard, warn, metrics = [], [], {}
        check_calibration_and_holdout(app, hard, warn, metrics, sealed_preholdout=True, stage="cal")
        assert not any("SURROGATE_FIDELITY" in h for h in hard), hard
        assert not any("TAIL_EXPLOSION" in h for h in hard), hard
        assert not any("ESS=12" in h or "R-hat=2.4" in h for h in hard), hard
        assert metrics.get("surrogate_fidelity_status") == "verified_ok", metrics

    # Direct clean-room repro path (_audit_surrogate_entries with w_map=None) must also pass cleanly
    hard_direct: list[str] = []
    warn_direct: list[str] = []
    metrics_direct: dict[str, Any] = {}
    _audit_surrogate_entries(cal, hard_direct, warn_direct, metrics_direct, label_prefix="cleanroom/calibration.json")
    assert not hard_direct, hard_direct
    assert metrics_direct.get("surrogate_fidelity_status") == "verified_ok", metrics_direct


def test_issue570_other_rejected_containers_list_and_zero_weight_in_hypotheses() -> None:
    """discarded_hypotheses, disqualified_hypotheses, list-shaped rejected_hypotheses, and zero-weight hypotheses.H2 skip cleanly."""
    # 1. Zero-weight H2 directly under hypotheses + pre-stacking rejected H3/H4 under sibling containers
    cal = {
        "sampler": {"method": "surrogate_smc", "ess": 520.0, "rhat_max": 1.01, "surrogate_audit": _ok_surrogate_audit()},
        "ensemble_stacking": {"weights": {"H1": 1.0, "H2": 0.0}},
        "hypotheses": {
            "H1": {"ess": 520.0, "rhat_max": 1.01, "surrogate_audit": _ok_surrogate_audit()},
            "H2": {"ess": 15.0, "rhat_max": 1.9, "surrogate_audit": _failed_surrogate_audit()},
        },
        "discarded_hypotheses": {
            "H3": {"surrogate_audit": _failed_surrogate_audit()},
        },
        "disqualified_hypotheses": [
            {"hypothesis": "H4", "status": "disqualified", "surrogate_audit": _failed_surrogate_audit()},
        ],
    }
    with tempfile.TemporaryDirectory() as td:
        app = Path(td)
        _write_minimal_cal_workspace(app, cal)
        hard, warn, metrics = [], [], {}
        check_calibration_and_holdout(app, hard, warn, metrics, sealed_preholdout=True, stage="cal")
        assert not any("SURROGATE_FIDELITY" in h for h in hard), hard

    hard_direct: list[str] = []
    _audit_surrogate_entries(cal, hard_direct, [], {})
    assert not hard_direct, hard_direct


def test_issue570_active_weighted_hypotheses_still_hard_fail_even_inside_rejected_container() -> None:
    """Anti-bypass: active H1 (w=1.0), active H2 (w=0.2), or minor positive H2 (w=0.03) MUST hard-fail SURROGATE_FIDELITY."""
    for weights, target_hyp in [
        ({"H1": 1.0, "H2": 0.0}, "H1"),
        ({"H1": 0.8, "H2": 0.2}, "H2"),
        ({"H1": 0.97, "H2": 0.03}, "H2"),
    ]:
        cal = {
            "sampler": {"method": "mcmc", "ess": 520.0, "rhat_max": 1.01},
            "ensemble_stacking": {"weights": weights},
            "rejected_hypotheses": {
                target_hyp: {
                    "status": "rejected",
                    "fit_diagnostics": {
                        "full_train": {"surrogate_approximation": True, "surrogate_audit": _failed_surrogate_audit()},
                    },
                }
            },
        }
        with tempfile.TemporaryDirectory() as td:
            app = Path(td)
            _write_minimal_cal_workspace(app, cal)
            hard, warn, metrics = [], [], {}
            check_calibration_and_holdout(app, hard, warn, metrics, sealed_preholdout=True, stage="cal")
            assert any("SURROGATE_FIDELITY" in h for h in hard), (weights, target_hyp, hard)

        hard_direct: list[str] = []
        _audit_surrogate_entries(cal, hard_direct, [], {})
        assert any("SURROGATE_FIDELITY" in h for h in hard_direct), (weights, target_hyp, hard_direct)

    # Also test list-shaped rejected_hypotheses smuggling active H1 AND anonymous list dict (fail-closed)
    for bad_list in [
        [{
            "hypothesis": "H1",
            "status": "rejected",
            "posterior_predictive": {"cases": {"mean": 1e6, "median": 20.0}},
            "fit_diagnostics": {"full_train": {"surrogate_audit": _failed_surrogate_audit()}},
        }],
        [{"status": "rejected", "surrogate_audit": _failed_surrogate_audit()}],
    ]:
        cal_list = {
            "sampler": {"method": "mcmc", "ess": 520.0, "rhat_max": 1.01},
            "ensemble_stacking": {"weights": {"H1": 1.0, "H2": 0.0}},
            "rejected_hypotheses": bad_list,
        }
        hard_l: list[str] = []
        _audit_surrogate_entries(cal_list, hard_l, [], {})
        assert any("SURROGATE_FIDELITY" in h for h in hard_l), (bad_list, hard_l)
        with tempfile.TemporaryDirectory() as td:
            app = Path(td)
            _write_minimal_cal_workspace(app, cal_list)
            hard_w, warn_w, metrics_w = [], [], {}
            check_calibration_and_holdout(app, hard_w, warn_w, metrics_w, sealed_preholdout=True, stage="cal")
            assert any("SURROGATE_FIDELITY" in h for h in hard_w), (bad_list, hard_w)
            if "posterior_predictive" in bad_list[0]:
                assert any("TAIL_EXPLOSION" in h for h in hard_w), (bad_list, hard_w)


def test_issue570_multi_model_reg_scenario_weights_and_post_unlock_still_fail() -> None:
    """Anti-bypass: multi_model_ensemble regularized_weights, scenario_weights, and disqualified_after_unlock MUST hard-fail."""
    # 1. multi_model_ensemble with regularized_weights["H2"]=0.25 -> H2 cannot hide in rejected_hypotheses
    cal_mm = _base_cal_with_h1()
    cal_mm["ensemble_stacking"]["ensemble_mode"] = "multi_model_ensemble"
    cal_mm["rejected_hypotheses"] = {"H2": {"status": "rejected", "surrogate_audit": _failed_surrogate_audit()}}
    hard_mm: list[str] = []
    _audit_surrogate_entries(cal_mm, hard_mm, [], {})
    assert any("SURROGATE_FIDELITY" in h for h in hard_mm), hard_mm

    # 2. scenario_weights["H2"]=0.2 -> H2 is in primary weights, MUST fail
    cal_sw = _base_cal_with_h1()
    cal_sw["ensemble_stacking"]["scenario_weights"] = {"H1": 0.8, "H2": 0.2}
    cal_sw["rejected_hypotheses"] = {"H2": {"status": "rejected", "surrogate_audit": _failed_surrogate_audit()}}
    hard_sw: list[str] = []
    _audit_surrogate_entries(cal_sw, hard_sw, [], {})
    assert any("SURROGATE_FIDELITY" in h for h in hard_sw), hard_sw

    # 3. disqualified_after_unlock=True -> NEVER exempt even when zero-weight in rejected_hypotheses
    cal_pu = _base_cal_with_h1()
    cal_pu["rejected_hypotheses"] = {
        "H2": {
            "status": "rejected",
            "disqualified": True,
            "disqualified_after_unlock": True,
            "surrogate_audit": _failed_surrogate_audit(),
            "posterior_predictive": {"cases": {"mean": 1e6, "median": 20.0}},
        }
    }
    with tempfile.TemporaryDirectory() as td:
        app = Path(td)
        _write_minimal_cal_workspace(app, cal_pu)
        hard_pu, warn_pu, metrics_pu = [], [], {}
        check_calibration_and_holdout(app, hard_pu, warn_pu, metrics_pu, sealed_preholdout=True, stage="cal")
        assert any("SURROGATE_FIDELITY" in h for h in hard_pu), hard_pu
        assert any("TAIL_EXPLOSION" in h for h in hard_pu), hard_pu


def test_issue570_fail_closed_when_all_hypotheses_fail() -> None:
    """Fail-closed: if NO active hypothesis has weight > 0.05 (all zero or empty weights), rejected_hypotheses MUST hard-fail."""
    for ens in [
        {"weights": {"H1": 0.0, "H2": 0.0}},
        {},
    ]:
        cal = {
            "sampler": {"method": "surrogate_smc", "ess": 520.0, "rhat_max": 1.01},
            "ensemble_stacking": ens,
            "rejected_hypotheses": {
                "H1": {"status": "rejected", "surrogate_audit": _failed_surrogate_audit()},
                "H2": {"status": "rejected", "surrogate_audit": _failed_surrogate_audit()},
            },
        }
        with tempfile.TemporaryDirectory() as td:
            app = Path(td)
            _write_minimal_cal_workspace(app, cal)
            hard, warn, metrics = [], [], {}
            check_calibration_and_holdout(app, hard, warn, metrics, sealed_preholdout=True, stage="cal")
            assert any("SURROGATE_FIDELITY" in h for h in hard), (ens, hard)

        hard_direct: list[str] = []
        _audit_surrogate_entries(cal, hard_direct, [], {})
        assert any("SURROGATE_FIDELITY" in h for h in hard_direct), (ens, hard_direct)


def test_issue570_nested_fold_inside_active_hyp_vs_fold_named_active_hyp() -> None:
    """Active H1.fit_diagnostics.fold1 is a fold (does not trigger full-train ESS), while active hyp named fold_H1 stays audited."""
    cal_nested_fold = {
        "sampler": {"method": "mcmc", "ess": 520.0, "rhat_max": 1.01},
        "ensemble_stacking": {"weights": {"H1": 1.0}},
        "hypotheses": {
            "H1": {
                "ess": 520.0,
                "rhat_max": 1.01,
                "fit_diagnostics": {
                    "fold1": {"ess": 120.0, "rhat_max": 1.03},
                },
            }
        },
    }
    with tempfile.TemporaryDirectory() as td:
        app = Path(td)
        _write_minimal_cal_workspace(app, cal_nested_fold)
        hard, warn, metrics = [], [], {}
        check_calibration_and_holdout(app, hard, warn, metrics, sealed_preholdout=True, stage="cal", is_deep=True)
        assert not any("ESS=120" in h for h in hard), hard

    cal_fold_named_hyp = {
        "sampler": {"method": "surrogate_smc", "ess": 520.0, "rhat_max": 1.01},
        "ensemble_stacking": {"weights": {"fold_H1": 1.0}},
        "hypotheses": {
            "fold_H1": {
                "ess": 30.0,
                "rhat_max": 1.01,
                "surrogate_audit": _failed_surrogate_audit(),
            }
        },
    }
    with tempfile.TemporaryDirectory() as td:
        app = Path(td)
        _write_minimal_cal_workspace(app, cal_fold_named_hyp)
        hard_f, warn_f, metrics_f = [], [], {}
        check_calibration_and_holdout(app, hard_f, warn_f, metrics_f, sealed_preholdout=True, stage="cal")
        assert any("SURROGATE_FIDELITY" in h for h in hard_f), hard_f
        assert any("ESS=30" in h for h in hard_f), hard_f
