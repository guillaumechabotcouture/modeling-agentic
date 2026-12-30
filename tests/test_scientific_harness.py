"""Unit & architectural contract tests for the domain-agnostic `scientific_harness` package."""
from __future__ import annotations

import ast
import io
import json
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
# Build banned-token pattern dynamically so even the test file stays clean of literal disease/geo words.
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


def test_evidence_manifest_validation_contamination_hashing_and_scanner(tmp_path: Path) -> None:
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
    # Both development note AND reuse note must appear in matrix
    assert "Inspected during Round 1 diagnostics" in md and "Shares records with src_controls" in md

    # Reject holdout contamination (Fit + Check), unknown/self parent, blank provenance, empty roles
    bad_mf = EvidenceManifest(
        study_name="bad_study",
        blocks=("B1", "B2"),
        sources=[
            EvidenceSourceSpec(
                source_id="s1",
                description="d",
                raw_origin="",
                builder_script="prep.py",
                cutoff_column="",
                roles_by_block={"B1": "Fit", "B2": "Check"},
                reuses_records_from=("s1", "missing_parent"),
            ),
            EvidenceSourceSpec(
                source_id="s2",
                description="d",
                raw_origin="reg",
                builder_script="prep.py",
                cutoff_column="t",
                roles_by_block={},
            ),
        ],
    )
    bad_aud = bad_mf.validate()
    assert bad_aud["pass"] is False
    err_txt = " | ".join(bad_aud["errors"])
    assert "holdout contamination" in err_txt
    assert "self-referential" in err_txt
    assert "unknown reuses_records_from" in err_txt
    assert "empty roles_by_block" in err_txt

    # Collision-resistant array/shape/dtype/string/nested hashing
    a_flat = np.zeros(4, dtype=np.float64)
    a_2x2 = np.zeros((2, 2), dtype=np.float64)
    a_int = np.zeros(4, dtype=np.int64)
    assert hash_array_bundle({"x": a_flat}, ("x",)) != hash_array_bundle({"x": a_2x2}, ("x",))
    assert hash_array_bundle({"x": a_flat}, ("x",)) != hash_array_bundle({"x": a_int}, ("x",))
    # Equal object-dtype string arrays must produce identical hashes regardless of memory pointers
    s1 = np.array(["alpha", "beta"], dtype=object)
    s2 = np.array(["alp" + "ha", "be" + "ta"], dtype=object)
    assert hash_array_bundle({"s": s1}, ("s",)) == hash_array_bundle({"s": s2}, ("s",))
    # Nested arrays (even large ones) must detect middle-element mutations
    big_a = np.arange(5000, dtype=np.float64)
    big_b = big_a.copy()
    big_b[2500] = -999.0
    assert hash_array_bundle({"m": [big_a]}, ("m",)) != hash_array_bundle({"m": [big_b]}, ("m",))
    # Unsupported custom object raises TypeError (no silent truncated str() fallback)
    with pytest.raises(TypeError):
        hash_array_bundle({"u": object()}, ("u",))

    # Scanner raises on missing file and matches case-insensitively
    with pytest.raises(FileNotFoundError):
        scan_builder_for_suspicious_overrides(tmp_path / "missing.py", (r"hack",))
    bad_script = tmp_path / "builder.py"
    bad_script.write_text("# hack: hardcode holdout multiplier = 0.5\nx = 1\n", encoding="utf-8")
    hits = scan_builder_for_suspicious_overrides(bad_script, (r"HARDCODE.*HOLDOUT",))
    assert len(hits) == 1 and hits[0]["line"] == 1


def test_cut_posterior_quadrature_quantiles_ties_tail_ess_and_nonfinite() -> None:
    # Exact continuous quadrature on uniform [0, 1] -> exact median 0.5, mean 0.5!
    q_unif = quadrature_1d_posterior(lambda _x: 0.0, np.linspace(0.0, 1.0, 21), n_stratified=8)
    assert q_unif["mean"] == pytest.approx(0.5, abs=1e-6)
    assert q_unif["q05_50_95"][1] == pytest.approx(0.5, abs=1e-6)
    assert np.mean(q_unif["stratified_draws"]) == pytest.approx(0.5, abs=1e-6)

    # Exact symmetric Gaussian on coarse 41-point grid -> zero half-step median bias!
    q_gauss = quadrature_1d_posterior(lambda x: -0.5 * x * x, np.linspace(-4.0, 4.0, 41), n_stratified=8)
    assert q_gauss["q05_50_95"][1] == pytest.approx(0.0, abs=1e-6)
    assert np.mean(q_gauss["stratified_draws"]) == pytest.approx(0.0, abs=1e-6)

    with pytest.raises(ValueError):
        quadrature_1d_posterior(lambda x: -x * x, np.array([1.0, 0.0]), n_stratified=4)

    # Equal-weight discrete mixture quantiles (fixes both [[0],[10]] Q95==10 and 1..8 median==4.5)
    comb_2 = combine_equal_weight_cut_summaries([np.array([0.0]), np.array([10.0])])
    assert comb_2["mean"] == pytest.approx(5.0)
    assert comb_2["q05_50_95"] == [0.0, 5.0, 10.0]
    comb_8 = combine_equal_weight_cut_summaries([np.arange(1.0, 9.0)])
    assert comb_8["q05_50_95"][1] == pytest.approx(4.5)
    comb_uneven = combine_equal_weight_cut_summaries([np.full(300, 1.0), np.full(25, 5.0)])
    assert comb_uneven["mean"] == pytest.approx(3.0)

    # Tied / constant chains MUST NOT give bogus R-hat 4.56; iid Bernoulli chains must pass R-hat <= 1.02
    const_ch = np.ones((4, 200, 1), dtype=np.float64)
    d_const = conditional_chain_diagnostics(const_ch)
    assert d_const["max_rhat"] == pytest.approx(1.0)
    assert d_const["min_ess_bulk"] == 0.0 and d_const["pass_strict_102_400"] is False

    rng = np.random.default_rng(123)
    bern_ch = rng.binomial(1, 0.5, size=(4, 600, 1)).astype(np.float64)
    d_bern = conditional_chain_diagnostics(bern_ch)
    assert d_bern["max_rhat"] <= 1.02

    # Non-finite Inf / NaN values MUST fail strict convergence immediately!
    inf_ch = rng.standard_normal((4, 500, 2))
    inf_ch[0, 10, 1] = float("inf")
    d_inf = conditional_chain_diagnostics(inf_ch)
    assert d_inf["pass_strict_102_400"] is False
    assert not np.isfinite(d_inf["max_rhat"])

    # Well-mixed iid Gaussian chains pass bulk & quantile-indicator tail ESS >= 400
    good_ch = rng.standard_normal((4, 800, 3))
    d_good = conditional_chain_diagnostics(good_ch, param_names=["a", "b", "c"])
    assert d_good["pass_strict_102_400"] is True

    # Sticky-tail chain: mixes well in bulk but stays stuck in the lower 5% tail for long runs -> low tail ESS!
    sticky = rng.standard_normal((4, 600, 1))
    sticky[0, :30, 0] = -3.0
    sticky[1, 300:330, 0] = -3.0
    d_sticky = conditional_chain_diagnostics(sticky)
    assert d_sticky["min_ess_tail"] < d_sticky["min_ess_bulk"]

    shift = summarize_feedback_shift(
        {"p1": {"mean": 1.0, "sd": 0.2}, "p2": {"mean": 0.0, "sd": 1.0}},
        {"p1": {"mean": 1.3, "sd": 0.1}, "p2": {"mean": 0.1, "sd": 1.0}},
        flag_sd_thresh=0.5,
    )
    assert shift["n_flagged"] == 1 and shift["flagged_params"] == ["p1"]


def test_multiscale_holdout_xray_validation_and_flags() -> None:
    obs = np.array([0, 0, 0, 8], dtype=np.float64)
    assert zero_run_lengths(obs) == [3]
    assert weighted_interval_score(10.0, np.full(100, 10.0)) == pytest.approx(0.0)

    # Matching total (8 vs 8) but missing 3-period lull MUST raise lull_miss!
    sim_flat = np.full((50, 4), 2.0, dtype=np.float64)
    xray_lull = evaluate_multiscale_holdout("Fold_Lull", obs, sim_flat, {"clinical": 5.0})
    assert xray_lull["red_flags"]["lull_miss"] is True

    # Small obs_sum=4 vs pred_median=382 MUST raise severe_median_miss!
    xray_small = evaluate_multiscale_holdout(
        "Fold_Small",
        np.array([1, 1, 1, 1], dtype=np.float64),
        np.full((40, 4), 95.5, dtype=np.float64),
        {"clinical": 10.0},
    )
    assert xray_small["red_flags"]["severe_median_miss"] is True

    # Horizon mismatch and negative counts raise ValueError
    with pytest.raises(ValueError):
        evaluate_multiscale_holdout("Bad_H", np.zeros(4), np.zeros((10, 6)), {})
    with pytest.raises(ValueError):
        evaluate_multiscale_holdout("Bad_Neg", np.array([-1.0, 2.0]), np.zeros((10, 2)), {})


def test_comparators_pareto_and_loo_pure_observable_evsi_oracles() -> None:
    # Nested dict bundling must be caught as 2 changed leaf fields!
    ref = {"model_id": "R", "nested": {"a": 1, "b": 2}, "rho": 0.5}
    assert verify_one_factor_comparators(ref, {"M1": {"model_id": "M1", "nested": {"a": 9, "b": 2}, "rho": 0.5}})["pass"]
    assert not verify_one_factor_comparators(
        ref, {"M2": {"model_id": "M2", "nested": {"a": 9, "b": 8}, "rho": 0.5}}
    )["pass"]

    # Missing or NaN median fails drift check
    assert not check_posterior_screen_drift({}, {"theta": (0.0, 2.0)})["pass"]
    assert not check_posterior_screen_drift({"theta": float("nan")}, {"theta": (0.0, 2.0)})["pass"]

    # Pareto preserves exact ties & handles negative outcomes cleanly
    hull = find_pareto_undominated_arms(
        {"A0": 0.0, "A1": 50.0, "A1_tie": 50.0, "A2": 80.0},
        {"A0": -100.0, "A1": -20.0, "A1_tie": -20.0, "A2": -30.0},
    )
    assert hull == ["A0", "A1", "A1_tie"]

    # Immutable PureObservableBundle rejects latent keys, nonfinite values, and mutation
    allowed = frozenset({"obs_sig", "obs_noise_1", "obs_noise_2", "obs_noise_3"})
    with pytest.raises(ValueError):
        build_pure_observable_bundle(0, "R", {"latent_param": 1.2}, lambda d: d, allowed)
    with pytest.raises(ValueError):
        PureObservableBundle(0, "R", {"obs_sig": float("nan")})
    b0 = build_pure_observable_bundle(0, "R", {"obs_sig": 1.0}, lambda d: d, allowed)
    with pytest.raises(TypeError):
        b0.observables["obs_sig"] = 999.0  # type: ignore[index]

    # Analytic Gaussian EVSI oracle + high-dim worthless noise control (regression for Claude P0-1!)
    rng = np.random.default_rng(101)
    n_d, m_r = 250, 32
    theta = rng.normal(0.0, 1.0, size=n_d)
    u_arm1 = 0.0 + 0.5 * theta  # outcome in arbitrary scale via lambda=100 -> NMB arm1 = 50*theta
    out = np.zeros((n_d, 2, m_r), dtype=np.float64)
    # Add real replicate MC noise so split-half cross-fitting is genuinely exercised!
    out[:, 1, :] = u_arm1[:, None] + rng.normal(0.0, 0.15, size=(n_d, m_r))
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
        {"study_id": "ANALYTIC_GAUSS", "cost_musd": 0.0004, "delay_mo": 0.0, "obs_specs": [("obs_sig", 1.0)]},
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
    # Analytic EVPI ~= 50 * phi(0) = 19.95; analytic EVSI(sd=1) ~= EVPI / sqrt(2) ~= 14.1
    st_g = res["studies"]["ANALYTIC_GAUSS"]
    st_n = res["studies"]["WORTHLESS_3D_NOISE"]
    assert 0.55 * res["evpi_raw_musd"] <= st_g["evsi_cf_signed_delay_adj_mean_musd"] <= res["evpi_raw_musd"]
    assert st_g["evsi_raw_delay_adj_musd"] <= res["evpi_raw_musd"] + 1e-12
    # Exact signed consistency even for $0.0004M cost!
    assert (st_g["evsi_cf_signed_delay_adj_mean_musd"] - st_g["cost_musd"]) == pytest.approx(
        st_g["enbs_cf_signed_mean_musd"], abs=1e-6
    )
    # Worthless 3D narrow-SD noise study MUST NOT inflate to 50%+ of EVPI AND must flag low ESS!
    assert st_n["low_ess_warning"] is True
    assert st_n["evsi_cf_signed_delay_adj_mean_musd"] < 0.25 * res["evpi_raw_musd"]
    assert res["studies"]["NULL_EMPTY"]["evsi_cf_signed_delay_adj_mean_musd"] == pytest.approx(0.0)

    # Misaligned bundle draw_index and nonpositive meas_sd raise ValueError
    with pytest.raises(ValueError):
        compute_crossfit_evpi_evsi(
            list(reversed(bundles)), ["Zero", "Linear"], out, cost, morb, studies, lambda_outcome_musd=100.0
        )
    with pytest.raises(ValueError):
        compute_crossfit_evpi_evsi(
            bundles, ["Zero", "Linear"], out, cost, morb,
            [{"study_id": "BAD_SD", "cost_musd": 0.0, "obs_specs": [("obs_sig", 0.0)]}],
            lambda_outcome_musd=100.0,
        )


def test_craft_cards_socratic_and_forensic_error_handling(tmp_path: Path) -> None:
    for phase in CRAFT_CARDS:
        assert "### " in get_craft_card(phase)
    with pytest.raises(ValueError):
        get_craft_card("nonexistent_phase")
    assert "The Omniscient Planner Trap" in format_craft_context(include_traps=True)
    assert len(SOCRATIC_LENSES) == 4
    soc = build_socratic_prompt("Plain English study summary.", phase="pre_build_design")
    assert "PRE-BUILD DESIGN INTERROGATION" in soc and "Walk a Day in the Field" in soc
    assert "three universal scientific invariants" in GENERIC_FORENSIC_PROMPT

    # Forensic auditor unlinks stale report and returns non-zero cleanly on missing binary / timeout
    stale_out = tmp_path / "audit.md"
    stale_out.write_text("OLD STALE REPORT", encoding="utf-8")
    with patch("subprocess.run", side_effect=FileNotFoundError("codex missing")):
        res_f = run_blind_forensic_audit(tmp_path, stale_out, report_relpath="rep.md")
    assert res_f["rc"] == 127 and "OLD STALE REPORT" not in stale_out.read_text(encoding="utf-8")

    # Socratic interrogator rejects empty/incomplete HTTP 200 payload (must NOT return rc=0!)
    class _EmptyResp:
        def __enter__(self) -> io.BytesIO:
            return io.BytesIO(json.dumps({"content": [], "stop_reason": "end_turn"}).encode("utf-8"))

        def __exit__(self, *_a: object) -> None:
            pass

    with patch("urllib.request.urlopen", return_value=_EmptyResp()):
        res_s = run_socratic_interrogation(
            "Brief", tmp_path / "soc.md", env={"ANTHROPIC_API_KEY": "fake-key"}
        )
    assert res_s["rc"] == 1
