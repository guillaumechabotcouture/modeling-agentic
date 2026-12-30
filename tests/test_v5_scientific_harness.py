"""Unit & architectural contract tests for the domain-agnostic `scientific_harness` package."""
from __future__ import annotations

import ast
import io
import json
import math
import pickle
import re
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from scientific_harness.comparator_and_voi import (
    PureObservableBundle,
    build_pure_observable_bundle,
    check_posterior_screen_drift,
    compute_crossfit_evpi_evsi,
    find_pareto_undominated_arms,
    verify_one_factor_comparators,
)
from scientific_harness.cut_posterior import (
    combine_equal_weight_cut_summaries,
    conditional_chain_diagnostics,
    quadrature_1d_posterior,
    summarize_feedback_shift,
)
from scientific_harness.evidence_manifest import (
    EvidenceManifest,
    EvidenceSourceSpec,
    hash_array_bundle,
    scan_builder_for_suspicious_overrides,
)
from scientific_harness.forensic_auditor import GENERIC_FORENSIC_PROMPT, run_blind_forensic_audit
from scientific_harness.modeling_craft import CRAFT_CARDS, format_craft_context, get_craft_card
from scientific_harness.multiscale_holdout import (
    evaluate_multiscale_holdout,
    weighted_interval_score,
    zero_run_lengths,
)
from scientific_harness.socratic_interrogator import (
    SOCRATIC_LENSES,
    build_socratic_prompt,
    run_socratic_interrogation,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
HARNESS_ROOT = REPO_ROOT / "scientific_harness"
_BANNED_PARTS = (
    "hi" + "v", "hc" + "v", "rs" + "v", "po" + "lio", "mala" + "ria", "den" + "gue",
    "meas" + "les", "co" + "vid", "tubercu" + "losis", "pertu" + "ssis", "typh" + "oid",
    "nirse" + "vimab", "palivi" + "zumab", "lenaca" + "pavir", "rsv" + "pref", "bo" + "pv",
    "wp" + "v1", "paki" + "stan", "afghani" + "stan", "tanza" + "nia", "south\\s+af" + "rica",
)
DOMAIN_LITERALS_RE = re.compile(r"\b(" + "|".join(_BANNED_PARTS) + r")\b", re.I)


def test_arch_zero_domain_literals_line_width_py310_and_dash_o_safe() -> None:
    py_files = sorted(p for p in HARNESS_ROOT.rglob("*.py") if "__pycache__" not in p.parts)
    assert len(py_files) >= 1
    for pf in py_files:
        src = pf.read_text(encoding="utf-8")
        rel = pf.relative_to(REPO_ROOT).as_posix()
        for lineno, line in enumerate(src.splitlines(), 1):
            assert len(line) <= 140, f"{rel}:{lineno} exceeds 140 chars ({len(line)})"
        assert DOMAIN_LITERALS_RE.search(src) is None, f"Domain literal found in {rel}"
        tree = ast.parse(src, filename=rel, feature_version=(3, 10))
        for node in ast.walk(tree):
            assert not isinstance(node, ast.Assert), f"Production assert forbidden for -O safety: {rel}:{node.lineno}"
    cp = subprocess.run(
        [
            sys.executable,
            "-O",
            "-c",
            (
                "import scientific_harness, scientific_harness.evidence_manifest, "
                "scientific_harness.cut_posterior, scientific_harness.multiscale_holdout, "
                "scientific_harness.comparator_and_voi, scientific_harness.forensic_auditor, "
                "scientific_harness.modeling_craft, scientific_harness.socratic_interrogator"
            ),
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert cp.returncode == 0, f"python -O import failed: {cp.stderr}"


def test_evidence_manifest_validation_transitive_contamination_and_hashing(tmp_path: Path) -> None:
    mf = EvidenceManifest(
        study_name="synthetic_epidemic_study",
        blocks=("B1", "B2", "B3"),
        sources=[
            EvidenceSourceSpec(
                source_id="src_controls",
                description="Control survey counts",
                raw_origin="registry_a",
                builder_script="prep.py",
                cutoff_column="month_idx",
                roles_by_block={"B1": "Input", "B2": "Fit"},
            ),
            EvidenceSourceSpec(
                source_id="src_cases",
                description="Clinical case counts",
                raw_origin="registry_b",
                builder_script="prep.py",
                cutoff_column="month_idx",
                roles_by_block={"B2": "Fit", "B3": "Fit"},
                reuses_records_from=("src_controls",),
                development_informed_notes="Inspected during Round 1 diagnostics",
            ),
        ],
    )
    aud = mf.validate()
    assert aud["pass"] is True
    assert aud["n_sources"] == 2
    assert len(aud["reused_record_flags"]) == 3
    md = mf.to_markdown_matrix()
    assert "Inspected during Round 1 diagnostics" in md and "Shares records with src_controls" in md

    # Reject transitive holdout contamination (Check -> mid -> Fit), blank builder_script, bad parents
    trans_mf = EvidenceManifest(
        study_name="transitive_leak",
        blocks=("B1", "B2"),
        sources=[
            EvidenceSourceSpec("fit_src", "d", "reg", "prep.py", "t", {"B1": "Fit"}),
            EvidenceSourceSpec("mid_src", "d", "reg", "prep.py", "t", {"B1": "Input"}, reuses_records_from=("fit_src",)),
            EvidenceSourceSpec("chk_src", "d", "reg", " ", "t", {"B2": "Check"}, reuses_records_from=("mid_src",)),
        ],
    )
    t_aud = trans_mf.validate()
    assert t_aud["pass"] is False
    t_err = " | ".join(t_aud["errors"])
    assert "Transitive holdout contamination" in t_err
    assert "blank builder_script" in t_err

    # Collision-resistant array, scalar, mapping-key, and pandas DataFrame/Series hashing
    a_flat = np.zeros(4, dtype=np.float64)
    a_2x2 = np.zeros((2, 2), dtype=np.float64)
    a_int = np.zeros(4, dtype=np.int64)
    assert hash_array_bundle({"x": a_flat}, ("x",)) != hash_array_bundle({"x": a_2x2}, ("x",))
    assert hash_array_bundle({"x": a_flat}, ("x",)) != hash_array_bundle({"x": a_int}, ("x",))
    assert hash_array_bundle({"x": np.int64(1)}, ("x",)) != hash_array_bundle({"x": np.float64(1.0)}, ("x",))
    assert hash_array_bundle({"m": {1: "a"}}, ("m",)) != hash_array_bundle({"m": {"1": "a"}}, ("m",))
    s1 = np.array(["alpha", "beta"], dtype=object)
    s2 = np.array(["alp" + "ha", "be" + "ta"], dtype=object)
    assert hash_array_bundle({"s": s1}, ("s",)) == hash_array_bundle({"s": s2}, ("s",))
    big_a = np.arange(5000, dtype=np.float64)
    big_b = big_a.copy()
    big_b[2500] = -999.0
    assert hash_array_bundle({"m": [big_a]}, ("m",)) != hash_array_bundle({"m": [big_b]}, ("m",))
    with pytest.raises(TypeError):
        hash_array_bundle({"u": object()}, ("u",))

    # Pandas 2.x/3.x DataFrame & Series column-preserving hashing (2^53 vs 2^53+1, text+NaN, mid-row diff)
    pd = pytest.importorskip("pandas")
    df1 = pd.DataFrame({"id": np.array([2**53, 1], dtype=np.int64), "txt": ["ok", float("nan")]})
    df2 = pd.DataFrame({"id": np.array([2**53 + 1, 1], dtype=np.int64), "txt": ["ok", float("nan")]})
    df3 = pd.DataFrame({"id": np.array([2**53, 1], dtype=np.float64), "txt": ["ok", float("nan")]})
    assert hash_array_bundle({"df": df1}, ("df",)) != hash_array_bundle({"df": df2}, ("df",))
    assert hash_array_bundle({"df": df1}, ("df",)) != hash_array_bundle({"df": df3}, ("df",))
    ser1 = pd.Series(np.arange(5000, dtype=np.int64))
    ser2 = ser1.copy()
    ser2.iloc[2500] = -1
    assert hash_array_bundle({"s": ser1}, ("s",)) != hash_array_bundle({"s": ser2}, ("s",))
    # Nullable Int64 extension dtype MUST preserve 64-bit precision alongside pd.NA!
    n1 = pd.Series([2**53, pd.NA], dtype="Int64")
    n2 = pd.Series([2**53 + 1, pd.NA], dtype="Int64")
    assert hash_array_bundle({"n": n1}, ("n",)) != hash_array_bundle({"n": n2}, ("n",))

    with pytest.raises(FileNotFoundError):
        scan_builder_for_suspicious_overrides(tmp_path / "missing.py", (r"hack",))
    bad_script = tmp_path / "builder.py"
    bad_script.write_text("# hack: hardcode holdout multiplier = 0.5\nx = 1\n", encoding="utf-8")
    hits = scan_builder_for_suspicious_overrides(bad_script, (r"HARDCODE.*HOLDOUT",))
    assert len(hits) == 1 and hits[0]["line"] == 1


def test_cut_posterior_quadrature_quantiles_ties_antithetic_ess_and_nonfinite() -> None:
    # Exact quadratic inversion on piecewise-linear density p(x) = 1 + x on [0, 1] -> median sqrt(2.5) - 1!
    q_lin = quadrature_1d_posterior(lambda x: math.log(1.0 + x), np.array([0.0, 1.0]), n_stratified=8)
    assert q_lin["q05_50_95"][1] == pytest.approx(math.sqrt(2.5) - 1.0, abs=1e-6)
    assert q_lin["mean"] == pytest.approx(5.0 / 9.0, abs=1e-6)

    q_unif = quadrature_1d_posterior(lambda _x: 0.0, np.linspace(0.0, 1.0, 21), n_stratified=8)
    assert q_unif["q05_50_95"][1] == pytest.approx(0.5, abs=1e-6)

    q_gauss = quadrature_1d_posterior(lambda x: -0.5 * x * x, np.linspace(-4.0, 4.0, 41), n_stratified=8)
    assert q_gauss["q05_50_95"][1] == pytest.approx(0.0, abs=1e-6)

    # Uneven replication [[0]*10, [10]] MUST return exact median 5.0 (equal 1/K weight!)
    comb_uneven_rep = combine_equal_weight_cut_summaries([np.zeros(10), np.array([10.0])])
    assert comb_uneven_rep["mean"] == pytest.approx(5.0)
    assert comb_uneven_rep["q05_50_95"] == [0.0, 5.0, 10.0]
    comb_8 = combine_equal_weight_cut_summaries([np.arange(1.0, 9.0)])
    assert comb_8["q05_50_95"][1] == pytest.approx(4.5)

    # Constant chains give R-hat 1.0 and ESS 0 (not bogus R-hat 4.56!)
    d_const = conditional_chain_diagnostics(np.ones((4, 200, 1), dtype=np.float64))
    assert d_const["max_rhat"] == pytest.approx(1.0)
    assert d_const["min_ess_bulk"] == 0.0 and d_const["pass_strict_102_400"] is False

    # Antithetic negatively autocorrelated chains achieve exact Geyer ESS > M*N!
    rng = np.random.default_rng(123)
    base = rng.standard_normal((4, 200, 1))
    anti = np.empty((4, 400, 1), dtype=np.float64)
    anti[:, 0::2, :] = base
    anti[:, 1::2, :] = -base
    d_anti = conditional_chain_diagnostics(anti)
    assert d_anti["min_ess_bulk"] > 4 * 400

    # Non-finite values fail strict convergence immediately
    inf_ch = rng.standard_normal((4, 500, 2))
    inf_ch[0, 10, 1] = float("inf")
    d_inf = conditional_chain_diagnostics(inf_ch)
    assert d_inf["pass_strict_102_400"] is False and not np.isfinite(d_inf["max_rhat"])

    good_ch = rng.standard_normal((4, 800, 3))
    assert conditional_chain_diagnostics(good_ch, param_names=["a", "b", "c"])["pass_strict_102_400"] is True

    # Sticky-tail chain has strictly lower quantile-indicator tail ESS than bulk ESS
    sticky = rng.standard_normal((4, 600, 1))
    sticky[0, :30, 0] = -3.0
    sticky[1, 300:330, 0] = -3.0
    d_sticky = conditional_chain_diagnostics(sticky)
    assert d_sticky["min_ess_tail"] < d_sticky["min_ess_bulk"]

    # NaN in feedback shift gets flagged explicitly
    sh_nan = summarize_feedback_shift({"p1": {"mean": float("nan"), "sd": 0.2}}, {"p1": {"mean": 1.0, "sd": 0.2}})
    assert sh_nan["n_flagged"] == 1


def test_multiscale_holdout_xray_validation_and_flags() -> None:
    obs = np.array([0, 0, 0, 8], dtype=np.float64)
    assert zero_run_lengths(obs) == [3]
    assert weighted_interval_score(10.0, np.full(100, 10.0)) == pytest.approx(0.0)

    xray_lull = evaluate_multiscale_holdout("Fold_Lull", obs, np.full((50, 4), 2.0), {"clinical": 5.0})
    assert xray_lull["red_flags"]["lull_miss"] is True

    xray_small = evaluate_multiscale_holdout(
        "Fold_Small", np.array([1.0, 1.0, 1.0, 1.0]), np.full((40, 4), 95.5), {"clinical": 10.0}
    )
    assert xray_small["red_flags"]["severe_median_miss"] is True

    with pytest.raises(ValueError):
        evaluate_multiscale_holdout("Bad_H", np.zeros(4), np.zeros((10, 6)), {})
    with pytest.raises(ValueError):
        evaluate_multiscale_holdout("Bad_Neg", np.array([-1.0, 2.0]), np.zeros((10, 2)), {})


def test_comparators_pareto_and_loo_pure_observable_evsi_oracles() -> None:
    # Missing key vs explicit None must count as a distinct change!
    ref = {"model_id": "R", "nested": {"a": 1, "b": 2}, "opt": None}
    assert not verify_one_factor_comparators(
        ref, {"M_miss": {"model_id": "M_miss", "nested": {"a": 9, "b": 2}}}
    )["pass"]
    assert verify_one_factor_comparators(
        ref, {"M_ok": {"model_id": "M_ok", "nested": {"a": 9, "b": 2}, "opt": None}}
    )["pass"]

    assert not check_posterior_screen_drift({}, {"theta": (0.0, 2.0)})["pass"]
    assert not check_posterior_screen_drift({"theta": float("nan")}, {"theta": (0.0, 2.0)})["pass"]

    hull = find_pareto_undominated_arms(
        {"A0": 0.0, "A1": 50.0, "A1_tie": 50.0, "A2": 80.0},
        {"A0": -100.0, "A1": -20.0, "A1_tie": -20.0, "A2": -30.0},
    )
    assert hull == ["A0", "A1", "A1_tie"]

    allowed = frozenset({"obs_sig", "obs_noise_1", "obs_noise_2", "obs_noise_3"})
    with pytest.raises(ValueError):
        build_pure_observable_bundle(0, "R", {"latent_param": 1.2}, lambda d: d, allowed)
    b0 = build_pure_observable_bundle(0, "R", {"obs_sig": 1.0}, lambda d: d, allowed)
    b0_unp = pickle.loads(pickle.dumps(b0))
    assert b0_unp == b0
    with pytest.raises(TypeError):
        b0_unp.observables["obs_sig"] = 999.0  # type: ignore[index]

    rng = np.random.default_rng(101)
    n_d, m_r = 250, 32
    theta = rng.normal(0.0, 1.0, size=n_d)
    out = np.zeros((n_d, 2, m_r), dtype=np.float64)
    out[:, 1, :] = (0.5 * theta)[:, None] + rng.normal(0.0, 0.15, size=(n_d, m_r))
    cost = np.zeros_like(out)
    morb = np.zeros_like(out)
    bundles = [
        build_pure_observable_bundle(
            i,
            "M0",
            {
                "obs_sig": float(theta[i]),
                "obs_noise_1": float(rng.normal(0.0, 1.0)),
                "obs_noise_2": float(rng.normal(0.0, 1.0)),
                "obs_noise_3": float(rng.normal(0.0, 1.0)),
            },
            lambda d: d,
            allowed,
        )
        for i in range(n_d)
    ]
    studies = [
        {"study_id": "ANALYTIC_GAUSS", "cost_musd": 0.000412345, "delay_mo": 0.0, "obs_specs": [("obs_sig", 1.0)]},
        {
            "study_id": "WORTHLESS_3D_NOISE",
            "cost_musd": 0.0,
            "delay_mo": 0.0,
            "obs_specs": [("obs_noise_1", 0.2), ("obs_noise_2", 0.2), ("obs_noise_3", 0.2)],
        },
        {"study_id": "NULL_EMPTY", "cost_musd": 0.0, "delay_mo": 0.0, "obs_specs": []},
    ]
    res = compute_crossfit_evpi_evsi(
        bundles, ["Zero", "Linear"], out, cost, morb, studies,
        lambda_outcome_musd=100.0, v_morbidity_musd=0.0, delay_horizon_mo=120.0, n_splits=16, seed=7,
    )
    res_rev = compute_crossfit_evpi_evsi(
        bundles, ["Zero", "Linear"], out, cost, morb, list(reversed(studies)),
        lambda_outcome_musd=100.0, v_morbidity_musd=0.0, delay_horizon_mo=120.0, n_splits=16, seed=7,
    )
    # Study-order invariant!
    assert res["studies"]["ANALYTIC_GAUSS"] == res_rev["studies"]["ANALYTIC_GAUSS"]
    st_g = res["studies"]["ANALYTIC_GAUSS"]
    st_n = res["studies"]["WORTHLESS_3D_NOISE"]
    assert 0.55 * res["evpi_raw_musd"] <= st_g["evsi_cf_signed_delay_adj_mean_musd"] <= res["evpi_raw_musd"]
    assert st_g["evsi_raw_delay_adj_musd"] <= res["evpi_raw_musd"] + 1e-12
    assert (st_g["evsi_cf_signed_delay_adj_mean_musd"] - st_g["cost_musd"]) == pytest.approx(
        st_g["enbs_cf_signed_mean_musd"], abs=1e-12
    )
    assert st_n["low_ess_warning"] is True
    assert st_n["evsi_cf_signed_delay_adj_mean_musd"] < 0.25 * res["evpi_raw_musd"]

    # Negative/NaN delay and negative/NaN/Inf cost MUST raise ValueError!
    for bad_delay in (-10.0, float("nan")):
        with pytest.raises(ValueError):
            compute_crossfit_evpi_evsi(
                bundles, ["Zero", "Linear"], out, cost, morb,
                [{"study_id": "BAD_D", "cost_musd": 0.0, "delay_mo": bad_delay, "obs_specs": [("obs_sig", 1.0)]}],
                lambda_outcome_musd=100.0,
            )
    for bad_cost in (-1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            compute_crossfit_evpi_evsi(
                bundles, ["Zero", "Linear"], out, cost, morb,
                [{"study_id": "BAD_C", "cost_musd": bad_cost, "delay_mo": 0.0, "obs_specs": [("obs_sig", 1.0)]}],
                lambda_outcome_musd=100.0,
            )


def test_craft_cards_socratic_and_forensic_error_handling(tmp_path: Path) -> None:
    for phase in CRAFT_CARDS:
        assert "### " in get_craft_card(phase)
    assert "The Omniscient Planner Trap" in format_craft_context(include_traps=True)
    assert len(SOCRATIC_LENSES) == 4
    assert "Walk a Day in the Field" in build_socratic_prompt("Brief.", phase="pre_build_design")
    assert "three universal scientific invariants" in GENERIC_FORENSIC_PROMPT

    # Empty Codex stdout with diagnostic stderr MUST fail (rc != 0), never treat stderr as a report!
    out_f = tmp_path / "audit.md"
    fake_cp = subprocess.CompletedProcess(args=["codex"], returncode=0, stdout="", stderr="auth warning only")
    with patch("subprocess.run", return_value=fake_cp):
        res_empty = run_blind_forensic_audit(tmp_path, out_f, report_relpath="rep.md")
    assert res_empty["rc"] == 1 and res_empty["chars"] == 0

    # Truncated Anthropic stop_reason="max_tokens" and missing OpenAI status MUST fail (rc == 1) & unlink stale!
    stale_s = tmp_path / "soc.md"
    stale_s.write_text("OLD STALE SOCRATIC", encoding="utf-8")

    class _TruncAnth:
        def __enter__(self) -> io.BytesIO:
            payload = {"content": [{"type": "text", "text": "partial"}], "stop_reason": "max_tokens"}
            return io.BytesIO(json.dumps(payload).encode("utf-8"))

        def __exit__(self, *_a: object) -> None:
            pass

    with patch("urllib.request.urlopen", return_value=_TruncAnth()):
        res_trunc = run_socratic_interrogation("Brief", stale_s, env={"ANTHROPIC_API_KEY": "k"})
    assert res_trunc["rc"] == 1 and "OLD STALE SOCRATIC" not in stale_s.read_text(encoding="utf-8")

    class _NoStatusOai:
        def __enter__(self) -> io.BytesIO:
            return io.BytesIO(json.dumps({"output_text": "partial"}).encode("utf-8"))

        def __exit__(self, *_a: object) -> None:
            pass

    with patch("urllib.request.urlopen", return_value=_NoStatusOai()):
        res_ns = run_socratic_interrogation("Brief", tmp_path / "soc2.md", env={"OPENAI_API_KEY": "k"})
    assert res_ns["rc"] == 1
