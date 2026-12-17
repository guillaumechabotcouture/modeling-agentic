"""Tests for v4.5.1 Scientific Rigor & Epistemic Hygiene Dashboard Panel and Coiled stress-task hooks."""
from __future__ import annotations

import ast
import json
import re
import shutil
import subprocess
import sys
import zipfile
from argparse import Namespace
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cloud import dmb_coiled_sweep as dcs  # noqa: E402
from v3 import calibration_dashboard as cd  # noqa: E402


def _make_rigor_workspace(
    tmp_path: Path,
    *,
    sealed: bool,
    headline_icer_violation: bool = False,
    ordering_violation: bool = False,
    zero_var_sweep: bool = False,
) -> tuple[Path, Path]:
    app_dir = tmp_path / "app"
    log_dir = tmp_path / "v3_logs"
    (app_dir / "output").mkdir(parents=True, exist_ok=True)
    (app_dir / "data_collected").mkdir(parents=True, exist_ok=True)
    (app_dir / "model").mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    # Contracts (pre-holdout safe)
    (app_dir / "decision_contract.yaml").write_text(
        yaml.safe_dump({
            "question": "Compare PolicyA vs StatusQuo over 10 years.",
            "parameter_ordering_constraints": ["beta_low < beta_high"],
            "contracted_sweeps": [
                {"name": "unit_cost_a", "low": 8.0, "high": 24.0},
                {"name": "waning_rate", "low": 0.05, "high": 0.15},
            ],
        }),
        encoding="utf-8",
    )

    # Holdout seal ledger (authoritative host file in log_dir)
    seal_doc = (
        {"seal_status": "sealed", "currently_sealed": True, "holdout_looks": 0}
        if sealed
        else {"seal_status": "unlocked", "currently_sealed": False, "holdout_looks": 1}
    )
    (log_dir / "holdout_seal_ledger.json").write_text(json.dumps(seal_doc), encoding="utf-8")
    (app_dir / "output" / "holdout_seal_audit.json").write_text(json.dumps(seal_doc), encoding="utf-8")

    # Calibration JSON with #531 burnin (cycle_averaged), dt_halving, #532 tension (omitted z_shift -> host recompute),
    # mislabeled prior_dominated, Deep Mode by_hypothesis + holdout hyp key that must be hidden while sealed,
    # and #532 parameter_ordering.
    cal = {
        "ess": 640.0,
        "rhat_max": 1.012,
        "burnin_equilibrium": {
            "passed": True,
            "burnin_stationarity_max_rel_drift": 0.0018,
            "burnin_dt_matches_prod_dt": True,
            "dt_prod": 1.0 / 52.0,
            "dt_burnin": 1.0 / 52.0,
            "max_rel_drift_tol": 0.05,
            "note": "Cycle-averaged burn-in over 2 periodic cycles.",
            "per_metric": {
                "incidence_stream": {
                    "cycle_averaged": True,
                    "n_cycles": 2,
                    "cycle_period_years": 1.0,
                    "cycle_mean_min": 100.0,
                    "cycle_mean_max": 100.18,
                    "cycle_peak_min": 180.0,
                    "cycle_peak_max": 180.25,
                    "raw_rel_drift": 0.42,
                    "rel_drift": 0.0018,
                    "start": 100.0,
                    "end": 100.12,
                    "passed": True,
                }
            },
        },
        "numerical_integrity": {
            "passed": True,
            "dt_base": 1.0 / 52.0,
            "dt_half": 1.0 / 104.0,
            "rtol": 0.05,
            "dt_halving_max_rel_diff": 0.0042,
            "per_metric": {
                "train_burden": {"base": 5000.0, "half": 4979.0, "rel_diff": 0.0042, "passed": True},
            },
        },
        "stage1_micro": {
            "contracted_params": ["efficacy_param"],
            "uncontracted_params": ["duration_param"],
        },
        "identifiability": {
            "n_free_params": 3,
            "n_train_obs": 36,
            "prior_dominated_params": ["beta_high"],
            "parameters": {
                # Omit z_shift -> dashboard must host-recompute |8.2 - 3.0| / 1.0 = 5.2 (>2.5 tension + mislabeled PD!)
                "beta_high": {
                    "prior_mean": 3.0,
                    "prior_sd": 1.0,
                    "prior_95ci": [1.04, 4.96],
                    "post_mean": 8.2,
                    "post_median": 8.15,
                    "post_sd": 0.4,
                    "post_95ci": [7.4, 9.0],
                    "outside_prior_95_frac": 0.99,
                    "identifiability": "prior_dominated",
                    "source": "Prior literature anchor A",
                },
                "beta_low": {
                    "prior_mean": 2.0,
                    "prior_sd": 0.5,
                    "prior_95ci": [1.02, 2.98],
                    "post_mean": 2.1,
                    "post_median": 2.1,
                    "post_sd": 0.15,
                    "post_95ci": [1.8, 2.4],
                    "z_shift": 0.2,
                    "outside_prior_95_frac": 0.0,
                    "identifiability": "data_constrained",
                },
            },
            "by_hypothesis": {
                "H2": {
                    "parameters": {
                        "reporting_frac": {
                            "prior_mean": 0.30,
                            "prior_sd": 0.10,
                            "post_mean": 0.48,
                            "post_median": 0.48,
                            "post_sd": 0.03,
                            "z_shift": 1.8,
                            "outside_prior_95_frac": 0.12,
                            "identifiability": "data_constrained",
                        }
                    }
                },
                "H2_holdout": {
                    "parameters": {
                        "SECRET_HOLDOUT_HYP_PARAM": {
                            "prior_mean": 1.0,
                            "prior_sd": 0.1,
                            "post_mean": 9.9,
                            "z_shift": 89.0,
                        }
                    }
                },
            },
        },
        "parameter_ordering": {
            "passed": not ordering_violation,
            "n_violated": 1 if ordering_violation else 0,
            "constraints": [
                {
                    "constraint": "beta_low < beta_high",
                    "violation_count": 12 if ordering_violation else 0,
                    "violation_frac": 0.04 if ordering_violation else 0.0,
                    "min_margin": -0.3 if ordering_violation else 5.2,
                    "passed": not ordering_violation,
                }
            ],
        },
    }
    (app_dir / "output" / "calibration.json").write_text(json.dumps(cal, indent=2), encoding="utf-8")

    # Verifier cal report
    vcal_hfs = []
    vcal_codes = []
    if ordering_violation:
        vcal_hfs.append("PHYSICAL_ORDERING_VIOLATION: 'beta_low < beta_high' violated in 12/300 draws")
        vcal_codes.append("PHYSICAL_ORDERING_VIOLATION")
    if zero_var_sweep:
        vcal_hfs.append("CONTRACTED_SWEEP_ZERO_VARIANCE: unit_cost_a pinned with zero variance")
        vcal_codes.append("CONTRACTED_SWEEP_ZERO_VARIANCE")
    (app_dir / "v3_verify_cal_report.json").write_text(
        json.dumps({
            "ok": not bool(vcal_hfs),
            "stage": "cal",
            "hard_codes": vcal_codes,
            "hard_failures": vcal_hfs,
            "warnings": [],
            "metrics": {
                "burnin_stationarity_max_rel_drift": 0.0018,
                "burnin_dt_matches_prod_dt": True,
                "dt_halving_max_rel_diff": 0.0042,
                "physical_ordering_constraints_declared": 1,
            },
        }),
        encoding="utf-8",
    )

    # Post-unlock files with unique leak sentinels!
    (app_dir / "output" / "model_spec.yaml").write_text(
        yaml.safe_dump({
            "fixed_parameters": {
                "gamma_fixed": {"value": 26.0, "source": "SENTINEL_MODEL_SPEC_FIXED_SRC", "rationale": "Clinical natural history"},
                "mu_fixed": {"value": 0.015, "source": "Census table", "rationale": "Demographic turnover"},
            },
            "base_topology_rationale": "SENTINEL_MODEL_SPEC_TOPOLOGY_RATIONALE two-stratum seasonal compartmental engine.",
        }),
        encoding="utf-8",
    )
    (app_dir / "output" / "holdout_eval.json").write_text(
        json.dumps({
            "holdout_design_mode": "program_conditioned",
            "holdout_decomposition": {
                "programmatic_shift_error": {"wape": 0.61},
                "structural_dynamics_error": {"wape": 0.14},
            },
            "structure_falsified": False,
            "interpretation": "SENTINEL_HOLDOUT_INTERP exogenous coverage ramp drove shift error while dynamics stayed stable.",
        }),
        encoding="utf-8",
    )
    (app_dir / "output" / "sensitivity.json").write_text(
        json.dumps({
            "psa_parameters": {
                "unit_cost_a": {"mean": 20.0, "sd": 0.0 if zero_var_sweep else 5.2},
                "waning_rate": {"mean": 0.15, "sd": 0.04},
            },
            "post_hoc_achievability": {
                "structural_falsification": False,
                "note": "SENTINEL_SENSITIVITY_PHA parameter shift explains residual.",
            },
        }),
        encoding="utf-8",
    )
    (app_dir / "output" / "claim_review.json").write_text(
        json.dumps({
            "all_policy_claims_withheld": bool(headline_icer_violation),
            "study_admission": "block" if headline_icer_violation else "admit",
            "note": "SENTINEL_CLAIM_REVIEW_UNLOCKED",
        }),
        encoding="utf-8",
    )
    if headline_icer_violation:
        brief_txt = (
            "# SENTINEL_BRIEF_TEXT Evaluation\n\n"
            "**Recommended strategy:** Adopt PolicyA immediately.\n\n"
            "| Strategy | ICER ($/DALY) |\n|---|---|\n| PolicyA | $380/DALY |\n"
        )
    else:
        brief_txt = (
            "# SENTINEL_BRIEF_TEXT Evaluation\n\n"
            "**Recommended strategy:** PolicyA is cost-effective under the budget cap.\n"
        )
    (app_dir / "output" / "publication_brief.md").write_text(brief_txt, encoding="utf-8")

    return app_dir, log_dir


def test_v451_rigor_extractor_unlocked_and_violation_detection(tmp_path: Path) -> None:
    app_dir, log_dir = _make_rigor_workspace(
        tmp_path / "clean",
        sealed=False,
        headline_icer_violation=False,
        ordering_violation=False,
        zero_var_sweep=False,
    )
    pl = cd.extract_workspace_payload(app_dir, log_dir=log_dir)
    rig = pl["scientific_rigor"]
    assert rig["present"] is True
    assert rig["allow_holdout"] is True
    assert rig["unlocked_sections_redacted"] is False

    # 1. Burn-in & dt-halving (#531)
    assert rig["burnin"]["status"] == "pass"
    assert rig["burnin"]["cycle_averaged"] is True
    assert rig["burnin"]["dt_matches_prod"] is True
    assert rig["burnin"]["max_rel_drift"] == pytest.approx(0.0018, abs=1e-4)
    assert len(rig["burnin"]["per_metric"]) == 1
    assert rig["dt_halving"]["status"] == "pass"
    assert rig["dt_halving"]["max_rel_diff"] == pytest.approx(0.0042, abs=1e-4)

    # 2. Prior tension host recomputation + mislabeled PD + Deep Mode (#532)
    pt = rig["prior_tension"]
    assert pt["n_tension"] == 2  # beta_high (host-recomputed z=5.2) + H2_holdout param (visible when unlocked)
    assert pt["n_moderate"] == 1
    assert pt["n_mislabeled_pd"] == 1
    assert pt["max_z_shift"] == pytest.approx(89.0, abs=0.1)
    by_name = {p["name"]: p for p in pt["parameters"]}
    assert by_name["beta_high"]["z_shift"] == pytest.approx(5.2, abs=0.05)
    assert by_name["beta_high"]["prior_posterior_tension"] is True
    assert by_name["beta_high"]["mislabeled_prior_dominated"] is True
    assert by_name["reporting_frac"]["hypothesis"] == "H2"
    assert by_name["beta_low"]["prior_posterior_tension"] is False

    # 3. Physical ordering & contracted sweeps (#532/#533)
    assert rig["parameter_ordering"]["status"] == "pass"
    assert "beta_low < beta_high" in rig["parameter_ordering"]["declared_constraints"]
    assert rig["contracted_sweeps"]["status"] == "pass"
    assert {s["name"] for s in rig["contracted_sweeps"]["declared"]} == {"unit_cost_a", "waning_rate"}
    assert rig["contracted_sweeps"]["stage1_contracted"] == ["efficacy_param"]

    # 4. Unlocked provenance, program-conditioned holdout decomposition & validation guard (#532/#533/#534)
    assert rig["provenance"]["present"] is True
    assert rig["provenance"]["n_fixed"] == 2
    assert "SENTINEL_MODEL_SPEC_TOPOLOGY_RATIONALE" in rig["provenance"]["base_topology_rationale"]
    assert rig["holdout_decomposition"]["program_conditioned_present"] is True
    assert rig["holdout_decomposition"]["programmatic_shift_error"] == pytest.approx(0.61, abs=1e-4)
    assert rig["holdout_decomposition"]["structural_dynamics_error"] == pytest.approx(0.14, abs=1e-4)
    assert rig["holdout_decomposition"]["post_hoc_achievability_present"] is True
    assert rig["validation_guard"]["headline_icer_clean"] is True
    assert rig["validation_guard"]["withheld_breach_clean"] is True
    assert rig["summary"]["validation_guard_status"] == "clean"

    # Now verify violations trigger FAIL pills & n_issues count
    app_bad, log_bad = _make_rigor_workspace(
        tmp_path / "viol",
        sealed=False,
        headline_icer_violation=True,
        ordering_violation=True,
        zero_var_sweep=True,
    )
    pl_bad = cd.extract_workspace_payload(app_bad, log_dir=log_bad)
    rig_bad = pl_bad["scientific_rigor"]
    assert rig_bad["parameter_ordering"]["status"] == "fail"
    assert rig_bad["contracted_sweeps"]["status"] == "fail"
    assert rig_bad["validation_guard"]["headline_icer_clean"] is False
    assert rig_bad["summary"]["validation_guard_status"] == "violation"
    assert rig_bad["summary"]["n_issues"] >= 5


def test_v451_strict_holdout_seal_isolation_payload_html_and_bundle(tmp_path: Path) -> None:
    app_dir, log_dir = _make_rigor_workspace(tmp_path / "sealed_case", sealed=True, headline_icer_violation=True)
    pl = cd.extract_workspace_payload(app_dir, log_dir=log_dir)
    rig = pl["scientific_rigor"]

    # Pre-holdout rigor panels ARE visible while sealed
    assert rig["present"] is True
    assert rig["allow_holdout"] is False
    assert rig["unlocked_sections_redacted"] is True
    assert rig["burnin"]["status"] == "pass"
    assert rig["dt_halving"]["status"] == "pass"
    assert rig["prior_tension"]["n_tension"] == 1
    assert rig["parameter_ordering"]["status"] == "pass"
    # Stage 2b PSA sweeps (`unit_cost_a`) live in sensitivity.json, which is NOT read while sealed -> honest 'unverified'
    assert rig["contracted_sweeps"]["status"] == "unverified"

    # Unlocked-only sections MUST be strictly None while sealed
    assert rig["provenance"] is None
    assert rig["holdout_decomposition"] is None
    assert rig["validation_guard"] is None
    assert rig["summary"]["holdout_decomp_status"] == "sealed"
    assert rig["summary"]["validation_guard_status"] == "sealed"

    # ZERO leak of ANY post-unlock sentinel in JSON payload, rendered HTML, OR packed .zip bundle!
    sentinels = (
        "SECRET_HOLDOUT_HYP_PARAM",
        "SENTINEL_MODEL_SPEC_FIXED_SRC",
        "SENTINEL_MODEL_SPEC_TOPOLOGY_RATIONALE",
        "SENTINEL_HOLDOUT_INTERP",
        "SENTINEL_SENSITIVITY_PHA",
        "SENTINEL_CLAIM_REVIEW_UNLOCKED",
        "SENTINEL_BRIEF_TEXT",
    )
    payload_str = json.dumps(pl)
    html_str = cd.render_html_string({"sweep_name": "seal_test", "generated_at": "now", "runs": [pl]}, live_mode=False)
    for tok in sentinels:
        assert tok not in payload_str, f"Holdout sentinel leaked into sealed payload: {tok}"
        assert tok not in html_str, f"Holdout sentinel leaked into sealed HTML: {tok}"

    bundle_zip, _ = cd.pack_run_bundle(tmp_path / "sealed_bundle.zip", app_dir=app_dir, log_dir=log_dir)
    with zipfile.ZipFile(bundle_zip, "r") as zf:
        names = zf.namelist()
        assert not any(n.endswith("holdout_eval.json") for n in names)
        assert not any(n.endswith("model_spec.yaml") for n in names)
        assert not any(n.endswith("sensitivity.json") for n in names)
        assert not any(n.endswith("publication_brief.md") for n in names)
        for nm in names:
            blob = zf.read(nm).decode("utf-8", errors="ignore")
            for tok in sentinels:
                assert tok not in blob, f"Holdout sentinel {tok} leaked into sealed bundle member {nm}"


def test_v451_js_syntax_and_rigor_view_render_in_node(tmp_path: Path) -> None:
    node_bin = shutil.which("node")
    if not node_bin:
        pytest.skip("node not installed")
    app_dir, log_dir = _make_rigor_workspace(tmp_path / "js_rigor", sealed=False)
    pl = cd.extract_workspace_payload(app_dir, log_dir=log_dir)
    html = cd.render_html_string({"sweep_name": "rigor_js", "generated_at": "now", "runs": [pl]}, live_mode=False)
    m = re.search(r"<script>(.*?)</script>", html, re.S)
    assert m is not None
    js_path = tmp_path / "dash_v451.js"
    js_path.write_text(m.group(1), encoding="utf-8")
    chk = subprocess.run([node_bin, "--check", str(js_path)], capture_output=True, text=True)
    assert chk.returncode == 0, chk.stderr

    harness = (
        "const elems = { 'subview-pane': { innerHTML: '' }, 'tooltip': { style: {} } };\n"
        "const document = {\n"
        "  addEventListener: () => {},\n"
        "  getElementById: id => elems[id] || (elems[id] = { innerHTML: '', style: {}, onclick: null }),\n"
        "  querySelectorAll: () => [],\n"
        "};\n"
        "const window = { innerWidth: 1200, innerHeight: 800, location: { search: '?tab=rigor', href: 'http://127.0.0.1/?tab=rigor' } };\n"
        + re.sub(r"\bresolveInitialDeepLink\(\);[\s\S]*$", "", m.group(1))
        + "\nresolveInitialDeepLink();\n"
        "if (currentSubView !== 'rigor') throw new Error('deep link failed: ' + currentSubView);\n"
        "renderRigorView(DATA.runs[0]);\n"
        "const out = elems['subview-pane'].innerHTML;\n"
        "if (!out.includes('<svg') || !out.includes('z=2.5 tension') || !out.includes('beta_high')) throw new Error('missing tension svg');\n"
        "if (!out.includes('SENTINEL_MODEL_SPEC_TOPOLOGY_RATIONALE') || !out.includes('Programmatic Shift Err')) throw new Error('missing unlocked cards');\n"
        "console.log('RIGOR_JS_OK', out.length);\n"
    )
    h_path = tmp_path / "harness_rigor.js"
    h_path.write_text(harness, encoding="utf-8")
    res = subprocess.run([node_bin, str(h_path)], capture_output=True, text=True, timeout=15)
    assert res.returncode == 0 and "RIGOR_JS_OK" in res.stdout, res.stderr


def test_v451_coiled_stress_task_discovery_local_data_and_truth_blinding(tmp_path: Path) -> None:
    dmb_root = tmp_path / "fake_dmb"
    tdir = dmb_root / "tasks_e2e_v2_stress" / "s3-synthetic-demo"
    (tdir / "environment" / "local_data").mkdir(parents=True)
    (tdir / "tests" / "_truth").mkdir(parents=True)
    (tdir / "instruction.md").write_text("# Stress Commission\nEvaluate StrategyA vs StatusQuo.\n", encoding="utf-8")
    (tdir / "environment" / "local_data" / "obs.csv").write_text("year,cases\n2018,100\n2019,110\n", encoding="utf-8")
    (tdir / "tests" / "_truth" / "truth.json").write_text(json.dumps({"secret_param": 5.2}), encoding="utf-8")

    # 1. locate_task_dir discovers tasks_e2e_v2_stress/
    found_dir, found_ds = dcs.locate_task_dir("s3-synthetic-demo", dmb_root=dmb_root)
    assert found_dir == tdir
    assert found_ds == dmb_root / "tasks_e2e_v2_stress"

    # 2. _detect_task_local_data resolves environment/local_data and rejects symlinks
    ld = dcs._detect_task_local_data(tdir)
    assert ld == (tdir / "environment" / "local_data").resolve()
    sym_tdir = tmp_path / "sym_task"
    (sym_tdir / "environment").mkdir(parents=True)
    (sym_tdir / "environment" / "local_data").symlink_to(tdir / "environment" / "local_data")
    with pytest.raises(ValueError, match="symlink"):
        dcs._detect_task_local_data(sym_tdir)

    # 3. assert_payload_blinded rejects truth.json / canonical_truth.json (case-insensitive)
    stage_bad = tmp_path / "stage_bad"
    (stage_bad / ".dmb_payload" / "local_data").mkdir(parents=True)
    (stage_bad / ".dmb_payload" / "instruction.md").write_text("# Valid commission text > 20 chars\n", encoding="utf-8")
    (stage_bad / ".dmb_payload" / "local_data" / "Truth.JSON").write_text("{}", encoding="utf-8")
    with pytest.raises(RuntimeError, match="BLINDING VIOLATION"):
        dcs.assert_payload_blinded(stage_bad)

    # 4. cmd_launch --dry-run auto-stages environment/local_data and never leaks tests/_truth/truth.json
    out_root = tmp_path / "out_sweeps"
    args = Namespace(
        sweep="stress-dry",
        tasks="s3-synthetic-demo",
        instruction_file=None,
        dmb_root=str(dmb_root),
        tasks_dir=None,
        out_root=str(out_root),
        tree=str(ROOT),
        env_file=str(tmp_path / "missing.env"),
        local_data_dir=None,
        local_data_exclude_regex=None,
        intervention_contract=None,
        prepared_intake_map=None,
        agent="v3",
        canary_check=False,
        micro_smoke=False,
        stop_after=None,
        acquire_cache_mode="off",
        acquire_cache_blob_prefix="",
        store_account="dummyacct",
        dry_run=True,
        budget_scope="ev",
        cpu=4,
        memory="16 GiB",
        pin_vm_type=None,
        cap_usd_per_vm=25.0,
        max_hours=4.0,
        mode="deep",
        builder_model="claude-fable-5-2",
        critic_model="gpt-rosalind-astra",
        critic_fallback_model="gpt-rosalind-astra",
        run_deadline=3600,
        poll_every=30,
        keep_on_failure=False,
        coiled_python=sys.executable,
        no_upfront_lab=False,
        max_upfront_lab_rounds=None,
        consortium_timeout=None,
        include_scratch_cache=False,
        keep_staged=True,
    )
    rc = dcs.cmd_launch(args)
    assert rc == 0
    manifest = json.loads((out_root / "stress-dry" / "sweep_manifest.json").read_text(encoding="utf-8"))
    jmeta = next(iter(manifest["jobs"].values()))
    assert jmeta["local_data_src"] == str(ld)
    staged_job = out_root / "stress-dry" / "staged" / jmeta["job_id"] / ".dmb_payload"
    assert (staged_job / "local_data" / "obs.csv").is_file()
    assert not any("truth" in p.name.lower() for p in staged_job.rglob("*"))

    # Bare mode refuses tasks that ship bundled local_data
    args_bare = Namespace(**vars(args))
    args_bare.agent = "bare"
    args_bare.sweep = "stress-bare-fail"
    with pytest.raises(SystemExit, match="bundled local_data"):
        dcs.cmd_launch(args_bare)


def test_v451_dashboard_zero_domain_literals_and_py310_ast() -> None:
    dash_files = sorted([
        ROOT / "v3" / "calibration_dashboard.py",
        ROOT / "v3" / "_contract_utils.py",
        *(p for p in (ROOT / "v3" / "_dashboard").rglob("*") if p.is_file() and p.suffix in (".py", ".html", ".css", ".js")),
        *(p for p in (ROOT / "v3" / "lib" / "_fit").rglob("*.py") if p.is_file()),
    ])
    sweep_src = (ROOT / "cloud" / "dmb_coiled_sweep.py").read_text(encoding="utf-8")
    ast.parse(sweep_src, filename="cloud/dmb_coiled_sweep.py", feature_version=(3, 10))
    # Zero disease/country domain literals across dashboard modules & static assets
    forbidden_re = re.compile(
        r"\b(?:polio|measles|malaria|dengue|cholera|pertussis|tuberculosis|covid|sars-cov|omicron|influenza|rsv|"
        r"pakistan|afghanistan|ethiopia|colombia|brazil|england|wales|nigeria|kenya|india|sweden|ukhsa|ons\s+cis)\b",
        re.I,
    )
    for fp in dash_files:
        src = fp.read_text(encoding="utf-8")
        if fp.suffix == ".py":
            ast.parse(src, filename=str(fp.relative_to(ROOT)), feature_version=(3, 10))
        hits = forbidden_re.findall(src)
        assert not hits, f"Domain literals found in {fp.relative_to(ROOT)}: {hits[:10]}"


def test_issue_535_prepare_consortium_workspace_and_rmtree_safe_readonly_sealed(tmp_path: Path) -> None:
    """Issue #535: prepare_consortium_workspace succeeds repeatedly with read-only sealed dirs and never chmods symlink targets."""
    import os
    from v3 import consortium as cons
    from v3.snapshots import _rmtree_safe

    app_dir = tmp_path / "app"
    sealed_dir = app_dir / "data_collected" / "sealed"
    nested_dir = sealed_dir / "sub"
    nested_dir.mkdir(parents=True)
    sealed_file = nested_dir / "heldout_stub.csv"
    sealed_file.write_text("year,val\n2020,1\n", encoding="utf-8")
    (app_dir / "decision_contract.yaml").write_text("question: Test\n", encoding="utf-8")

    # Lock permissions to 0o444 (file) and 0o555 (dirs), mirroring holdout_seal read-only quarantine
    os.chmod(sealed_file, 0o444)
    os.chmod(nested_dir, 0o555)
    os.chmod(sealed_dir, 0o555)

    work_dir = tmp_path / "work_B"
    try:
        # First call copies read-only sealed tree into work_dir
        cons.prepare_consortium_workspace(app_dir, work_dir)
        assert (work_dir / "data_collected" / "sealed" / "sub" / "heldout_stub.csv").is_file()
        # Second call on the SAME work_dir must NOT raise FileExistsError or PermissionError!
        cons.prepare_consortium_workspace(app_dir, work_dir)
        assert (work_dir / "data_collected" / "sealed" / "sub" / "heldout_stub.csv").is_file()

        # Verify _rmtree_safe handles 0o444 dir AND never modifies external symlink target permissions
        ext_target = tmp_path / "external_ro.txt"
        ext_target.write_text("keep_me_ro", encoding="utf-8")
        os.chmod(ext_target, 0o444)
        trap_dir = tmp_path / "trap_tree"
        (trap_dir / "locked_dir").mkdir(parents=True)
        (trap_dir / "locked_dir" / "inner.txt").write_text("x", encoding="utf-8")
        (trap_dir / "ext_link").symlink_to(ext_target)
        os.chmod(trap_dir / "locked_dir" / "inner.txt", 0o444)
        os.chmod(trap_dir / "locked_dir", 0o444)
        _rmtree_safe(trap_dir)
        assert not trap_dir.exists()
        assert ext_target.is_file() and (ext_target.stat().st_mode & 0o777) == 0o444
    finally:
        # Restore writable bits so pytest tmp_path cleanup succeeds cleanly
        for p, mode in ((sealed_dir, 0o700), (nested_dir, 0o700), (sealed_file, 0o600)):
            if p.exists():
                os.chmod(p, mode)
        ext_p = tmp_path / "external_ro.txt"
        if ext_p.exists():
            os.chmod(ext_p, 0o600)
        if work_dir.exists():
            _rmtree_safe(work_dir)


def test_v451_verifier_parity_and_sealed_preholdout_isolation(tmp_path: Path) -> None:
    """Batch A hardening: exact verifier parity on burn-in/dt-halving/ordering/sweeps and sealed_preholdout isolation."""
    from v3._verifier.common import _extract_contracted_sweep_params, _extract_declared_ordering_constraints

    # 1. Sealed_preholdout=True MUST NOT read output/model_spec.yaml
    ws = tmp_path / "ws_parity"
    (ws / "output").mkdir(parents=True)
    (ws / "decision_contract.yaml").write_text(
        yaml.safe_dump({"parameter_ordering_constraints": ["beta_a < beta_b"]}),
        encoding="utf-8",
    )
    (ws / "output" / "model_spec.yaml").write_text(
        yaml.safe_dump({
            "parameter_ordering_constraints": ["secret_post_unlock_a < secret_post_unlock_b"],
            "contracted_sweeps": [{"name": "secret_post_unlock_cost", "low": 1.0, "high": 5.0}],
        }),
        encoding="utf-8",
    )
    ord_sealed = _extract_declared_ordering_constraints(ws, sealed_preholdout=True)
    assert len(ord_sealed) == 1 and ord_sealed[0][0] == "beta_a"
    sw_sealed = _extract_contracted_sweep_params(ws, sealed_preholdout=True)
    assert "secret_post_unlock_cost" not in sw_sealed

    # 2. Forged burn-in atol=1e9 AND cross-hypothesis exemption MUST fail identically to verifier!
    (ws / "output" / "calibration.json").write_text(
        json.dumps({
            "burnin_equilibrium": {
                "passed": True,
                "non_stationary_justified": True,
                "non_stationary_rationale": "Only top-level justification, must not exempt H2.",
                "dt_prod": 0.01,
                "dt_burnin": 0.01,
                "atol": 1e9,
                "max_rel_drift": 0.001,
                "per_metric": {"cases": {"prev_total": 100.0, "last_total": 180.0, "rel_drift": 0.80, "passed": True}},
            },
            "hypotheses": {
                "H2": {
                    "burnin_equilibrium": {
                        "passed": True,
                        "dt_prod": 0.01,
                        "dt_burnin": 0.01,
                        "per_metric": {"cases": {"prev_total": 100.0, "last_total": 140.0, "rel_drift": 0.40, "passed": True}},
                    }
                }
            },
            "numerical_integrity": {
                "dt_base": 0.02,
                "dt_half": 0.01,
                "rtol": 0.05,
                "values_base": {"cum_cases": 1000.0},
                "values_half": {"cum_cases": 1005.0},
            },
        }),
        encoding="utf-8",
    )
    pl = cd.extract_workspace_payload(ws, log_dir=None)
    rig = pl["scientific_rigor"]
    assert rig["burnin"]["status"] == "fail"
    assert rig["dt_halving"]["status"] == "pass"
    assert rig["dt_halving"]["max_rel_diff"] == pytest.approx(5.0 / 1005.0, abs=1e-4)
    # Ordering declared in contract with ZERO calibration evidence or verifier report -> unverified (never green pass!)
    assert rig["parameter_ordering"]["status"] == "unverified"

    # 3. Validation guard fails closed ('unverified') when claim_review withholds policy but publication_brief.md is missing!
    ws_vg = tmp_path / "ws_vg"
    (ws_vg / "output").mkdir(parents=True)
    (ws_vg / "output" / "calibration.json").write_text(json.dumps({"ess": 500}), encoding="utf-8")
    (ws_vg / "output" / "holdout_seal_audit.json").write_text(
        json.dumps({"schema_version": "4.5", "seal_status": "unlocked", "holdout_looks": 1}),
        encoding="utf-8",
    )
    (ws_vg / "output" / "claim_review.json").write_text(
        json.dumps({"all_policy_claims_withheld": True, "study_admission": "block"}),
        encoding="utf-8",
    )
    pl_vg = cd.extract_workspace_payload(ws_vg, log_dir=None)
    assert pl_vg["scientific_rigor"]["summary"]["validation_guard_status"] == "unverified"


def test_v451_pack_run_bundle_symlink_log_dir_and_claim_review_fail_closed(tmp_path: Path) -> None:
    """Codex P0-2 / Claude #11: symlinked log_dir fails closed to sealed & strips output/claim_review.json and holdout keys."""
    app_dir, real_log_dir = _make_rigor_workspace(tmp_path / "run_src", sealed=False, headline_icer_violation=False)
    # Forge self-declared pre_policy source in agent-writable output/claim_review.json + add posterior_draws_summary.json
    (app_dir / "output" / "claim_review.json").write_text(
        json.dumps({"source": "pre_policy_cal", "note": "SECRET_AGENT_CLAIM_REVIEW"}),
        encoding="utf-8",
    )
    (app_dir / "output" / "posterior_draws_summary.json").write_text(
        json.dumps({"H1": {"beta": 1.2}, "H2_holdout": {"SECRET_DRAWS_LEAK": 99.0}}),
        encoding="utf-8",
    )
    (app_dir / "v3_run_meta.json").write_text(
        json.dumps({"status": "completed", "holdout_wape": 0.99, "claim_review": {"note": "SECRET_META_CR"}}),
        encoding="utf-8",
    )
    sym_logs = tmp_path / "sym_logs"
    sym_logs.symlink_to(real_log_dir)

    bundle_zip, _ = cd.pack_run_bundle(tmp_path / "symlink_fail_closed.zip", app_dir=app_dir, log_dir=sym_logs)
    with zipfile.ZipFile(bundle_zip, "r") as zf:
        names = zf.namelist()
        assert not any(n.endswith("output/claim_review.json") for n in names)
        assert not any(n.endswith("output/model_spec.yaml") for n in names)
        assert not any(n.endswith("output/holdout_eval.json") for n in names)
        blob = "\n".join(zf.read(n).decode("utf-8", errors="ignore") for n in names)
        for secret in ("SECRET_AGENT_CLAIM_REVIEW", "SECRET_DRAWS_LEAK", "SECRET_META_CR", "SECRET_HOLDOUT_HYP_PARAM"):
            assert secret not in blob


def test_v451_js_renderer_null_safety_and_sealed_fail_closed(tmp_path: Path) -> None:
    """JS hardening: missing allow_holdout fails closed, null param names/NaN z_shift don't crash, tol=0 renders 0.0%."""
    node_bin = shutil.which("node")
    if not node_bin:
        pytest.skip("node not installed")
    malformed_run = {
        "id": "malformed",
        "label": "Malformed Run",
        "scientific_rigor": {
            "present": True,
            "allow_holdout": None,
            "unlocked_sections_redacted": False,
            "summary": {"n_hard_issues": 1, "n_warnings": 0, "n_issues": 1, "burnin_status": "pass", "dt_halving_status": "missing", "ordering_status": "unverified", "sweeps_status": "missing", "holdout_decomp_status": "sealed", "validation_guard_status": "sealed"},
            "burnin": {"present": True, "status": "pass", "max_rel_drift": 0.0, "tol": 0, "cycle_averaged": False, "dt_matches_prod": True, "per_metric": []},
            "dt_halving": {"present": False, "status": "missing", "per_metric": []},
            "prior_tension": {
                "present": True,
                "n_total": 2,
                "n_tension": 2,
                "n_moderate": 0,
                "n_mislabeled_pd": 0,
                "max_z_shift": 120.0,
                "parameters": [{"name": None, "hypothesis": None, "z_shift": "NaN", "prior_posterior_tension": True}, {"name": "extreme_p", "z_shift": 120.0, "prior_posterior_tension": True}],
            },
            "parameter_ordering": {"present": True, "status": "unverified", "declared_constraints": ["a < b"], "constraints": [], "verifier_violations": [], "missing_parameters": []},
            "contracted_sweeps": {"present": False, "status": "missing", "declared": [], "zero_variance_hits": [], "stage1_contracted": [], "stage1_uncontracted": []},
            "provenance": {"present": True, "n_fixed": 1, "fixed_parameters": [{"name": "SHOULD_NOT_RENDER"}], "base_topology_rationale": "SHOULD_NOT_RENDER"},
            "holdout_decomposition": None,
            "validation_guard": None,
        },
    }
    html = cd.render_html_string({"sweep_name": "malformed_js", "generated_at": "now", "runs": [malformed_run]}, live_mode=False)
    m = re.search(r"<script>(.*?)</script>", html, re.S)
    assert m is not None
    harness = (
        "const elems = { 'subview-pane': { innerHTML: '' }, 'tooltip': { style: {} } };\n"
        "const document = {\n"
        "  addEventListener: () => {},\n"
        "  getElementById: id => elems[id] || (elems[id] = { innerHTML: '', style: {}, onclick: null }),\n"
        "  querySelectorAll: () => [],\n"
        "};\n"
        "const window = { innerWidth: 1200, innerHeight: 800, location: { search: '?tab=rigor', href: 'http://127.0.0.1/?tab=rigor' } };\n"
        + re.sub(r"\bresolveInitialDeepLink\(\);[\s\S]*$", "", m.group(1))
        + "\nrenderRigorView(DATA.runs[0]);\n"
        "const out = elems['subview-pane'].innerHTML;\n"
        "if (out.includes('SHOULD_NOT_RENDER')) throw new Error('Leaked unlocked section when allow_holdout !== true');\n"
        "if (!out.includes('tol 0.0%')) throw new Error('Zero tol coerced to default: ' + out.slice(0, 600));\n"
        "if (!out.includes('&gt;99')) throw new Error('Missing escaped >99 badge for extreme z_shift');\n"
        "console.log('MALFORMED_JS_OK');\n"
    )
    h_path = tmp_path / "harness_malformed.js"
    h_path.write_text(harness, encoding="utf-8")
    res = subprocess.run([node_bin, str(h_path)], capture_output=True, text=True, timeout=15)
    assert res.returncode == 0 and "MALFORMED_JS_OK" in res.stdout, res.stderr


def test_v451_orchestrator_pre_access_seal_priority_and_payload_cleanup(tmp_path: Path) -> None:
    """Batch B: pre_access_holdout_seal overrides _BLINDING_CLAUSE_RE deferral and deletes .dmb_payload/local_data pre-Stage-1."""
    from v3.orchestrator import V3Config, V3Orchestrator

    payload_root = tmp_path / "staged" / ".dmb_payload"
    local_data = payload_root / "local_data"
    local_data.mkdir(parents=True)
    (local_data / "surv.csv").write_text("year,cases\n2019,100\n2020,110\n2021,999\n", encoding="utf-8")
    (local_data / "heldout_trial_2022.csv").write_text("year,effect\n2022,0.12\n", encoding="utf-8")
    seal_yaml = payload_root / "pre_access_holdout_seal.yaml"
    seal_yaml.write_text(
        yaml.safe_dump({
            "holdout_seal": {
                "mode": "tabular_filter",
                "strict_single_look": True,
                "rules": [{"glob": "surv.csv", "column": "year", "op": ">=", "value": 2021}],
                "withhold_files": ["heldout_trial_2022.csv"],
            }
        }),
        encoding="utf-8",
    )

    app_dir = tmp_path / "app"
    log_dir = tmp_path / "logs"
    state_dir = tmp_path / "state"
    seen: dict[str, Any] = {}

    def _stub_builder(tag: str, prompt: str, **kwargs: Any) -> dict[str, Any]:
        seen["tag"] = tag
        seen["prompt"] = prompt
        seen["payload_local_exists_at_stage1"] = local_data.exists()
        seen["trial_exists_in_data_collected"] = any("heldout_trial_2022" in p.name for p in (app_dir / "data_collected").rglob("*"))
        surv_files = list((app_dir / "data_collected").rglob("surv.csv"))
        seen["surv_text_at_stage1"] = surv_files[0].read_text(encoding="utf-8") if surv_files else ""
        # Write minimal decision_contract.yaml so stop_after='intake' completes cleanly
        (app_dir / "decision_contract.yaml").write_text(
            yaml.safe_dump({"question": "Test", "holdout_seal": yaml.safe_load(seal_yaml.read_text(encoding="utf-8"))["holdout_seal"]}),
            encoding="utf-8",
        )
        return {"rc": 0, "cost_usd": 0.01, "final_text": "ok"}

    orch = V3Orchestrator(
        V3Config(
            app_dir=app_dir,
            log_dir=log_dir,
            state_dir=state_dir,
            local_data_dir=local_data,
            pre_access_holdout_seal=seal_yaml,
            enable_stage125_gate=False,
            stop_after="intake",
        ),
        builder_runner=_stub_builder,
    )
    # Instruction intentionally includes "withhold" & "blinded" matching _BLINDING_CLAUSE_RE!
    orch.run("Evaluate InterventionX; withhold policy recommendations if blinded holdout fails.")
    assert seen["tag"] == "stage1_acquire_eda"
    assert seen["payload_local_exists_at_stage1"] is False  # ephemeral .dmb_payload/local_data deleted before Stage 1!
    assert seen["trial_exists_in_data_collected"] is False
    assert "2021,999" not in seen["surv_text_at_stage1"]
    assert "heldout_trial_2022.csv" not in seen["prompt"]
    assert "Host Pre-Access Holdout Seal Active" in seen["prompt"]


def test_v451_coiled_sweep_hardening_pre_seal_blinding_and_stress_grading(tmp_path: Path) -> None:
    """Batch B: Coiled symlink/traversal/hash blinding, pre_access_holdout_seal staging, and stress-task grading dispatch."""
    dmb_root = tmp_path / "fake_dmb"
    tdir = dmb_root / "tasks_e2e_v2_stress" / "s4-stress-demo"
    (tdir / "environment" / "local_data").mkdir(parents=True)
    (tdir / "tests" / "_truth").mkdir(parents=True)
    (tdir / "instruction.md").write_text("# S4 Commission\nEvaluate InterventionX vs StatusQuo.\n", encoding="utf-8")
    (tdir / "environment" / "local_data" / "surv.csv").write_text("year,cases\n2019,100\n", encoding="utf-8")
    seal_cfg = {"holdout_seal": {"mode": "tabular_filter", "rules": [{"glob": "surv.csv", "column": "year", "op": ">=", "value": 2021}]}}
    (tdir / "environment" / "pre_access_holdout_seal.yaml").write_text(yaml.safe_dump(seal_cfg), encoding="utf-8")
    truth_bytes = json.dumps({"task_id": "s4-stress-demo", "secret_token": "DO_NOT_LEAK_HASH_CHECK_1234567890"}).encode("utf-8")
    (tdir / "tests" / "_truth" / "truth.json").write_bytes(truth_bytes)

    # 1. locate_task_dir rejects traversal and symlinked instruction.md
    with pytest.raises(ValueError, match="Invalid task_id"):
        dcs.locate_task_dir("../escape", dmb_root=dmb_root)
    sym_task = dmb_root / "tasks_e2e_v2_stress" / "sym-instr-task"
    sym_task.mkdir(parents=True)
    (sym_task / "instruction.md").symlink_to(tdir / "instruction.md")
    with pytest.raises(ValueError, match="symlink"):
        dcs.locate_task_dir("sym-instr-task", dmb_root=dmb_root)

    # 2. _detect_task_local_data rejects inner symlinks
    bad_ld_task = dmb_root / "tasks_e2e_v2_stress" / "inner-sym-task"
    (bad_ld_task / "environment" / "local_data").mkdir(parents=True)
    (bad_ld_task / "environment" / "local_data" / "sneaky.csv").symlink_to(tdir / "tests" / "_truth" / "truth.json")
    with pytest.raises(ValueError, match="symlinks"):
        dcs._detect_task_local_data(bad_ld_task)

    # 3. assert_payload_blinded rejects truth.json.gz AND renamed content-hash match of tests/_truth/truth.json
    st_gz = tmp_path / "st_gz"
    (st_gz / ".dmb_payload").mkdir(parents=True)
    (st_gz / ".dmb_payload" / "instruction.md").write_text("# Valid commission > 20 bytes.\n", encoding="utf-8")
    (st_gz / ".dmb_payload" / "truth.json.gz").write_bytes(b"fakegz")
    with pytest.raises(RuntimeError, match="BLINDING VIOLATION"):
        dcs.assert_payload_blinded(st_gz, task_dir=tdir)

    st_hash = tmp_path / "st_hash"
    (st_hash / ".dmb_payload").mkdir(parents=True)
    (st_hash / ".dmb_payload" / "instruction.md").write_text("# Valid commission > 20 bytes.\n", encoding="utf-8")
    (st_hash / ".dmb_payload" / "innocent_looking.dat").write_bytes(truth_bytes)
    with pytest.raises(RuntimeError, match="matches grading artifact"):
        dcs.assert_payload_blinded(st_hash, task_dir=tdir)

    # 4. Pre-access seal auto-detection + build_vm_job_command passthrough
    seal_found = dcs._detect_task_pre_access_seal(tdir)
    assert seal_found == (tdir / "environment" / "pre_access_holdout_seal.yaml").resolve()
    cmd = dcs.build_vm_job_command(
        cluster_prefix="ev-dmb-s4", job_id="s4-abcd", task_id="s4-stress-demo",
        staged_dir=tmp_path / "st", vm_job_out=tmp_path / "out", store_prefix="outputs/dmb/s/s4",
        cpu=4, memory="16 GiB", pin_vm_type=None, cap_usd=10.0, budget_scope="ev", max_hours=1.0,
        mode="deep", builder_model="claude", critic_model="gpt", critic_fallback_model="gpt",
        run_deadline_s=3600, secret_env_names=[],
        local_data_rel_dir=".dmb_payload/local_data",
        pre_access_holdout_seal_rel_path=".dmb_payload/pre_access_holdout_seal.yaml",
    )
    assert "--pre-access-holdout-seal" in cmd
    assert cmd[cmd.index("--pre-access-holdout-seal") + 1] == ".dmb_payload/pre_access_holdout_seal.yaml"

    # 5. grade_assembled_trial stress-task dispatch distinguishes legitimate benchmark fail (rc=1 + valid report) from crash
    gen_pkg = dmb_root / "generators" / "v45_stress"
    gen_pkg.mkdir(parents=True)
    (dmb_root / "generators" / "__init__.py").write_text("", encoding="utf-8")
    (gen_pkg / "__init__.py").write_text("", encoding="utf-8")
    (gen_pkg / "grade_stress_suite.py").write_text(
        "import argparse, json, sys\n"
        "from pathlib import Path\n"
        "ap = argparse.ArgumentParser()\n"
        "ap.add_argument('--task'); ap.add_argument('--workspace'); ap.add_argument('--truth')\n"
        "ap.add_argument('--out-report', type=Path); ap.add_argument('--out-logs-dir', type=Path)\n"
        "ap.add_argument('--skip-repro', action='store_true')\n"
        "a = ap.parse_args()\n"
        "if 'crash' in a.workspace: sys.exit(2)\n"
        "passed = 'pass' in a.workspace\n"
        "rep = {'task_id': a.task, 'passed': passed, 'overall_score': 0.91 if passed else 0.25}\n"
        "a.out_report.write_text(json.dumps(rep), encoding='utf-8')\n"
        "sys.exit(0 if passed else 1)\n",
        encoding="utf-8",
    )
    fake_dmb_bin = tmp_path / "fake_bin" / "dmb"
    fake_dmb_bin.parent.mkdir(parents=True)
    fake_dmb_bin.write_text("#!/bin/sh\nexit 99\n", encoding="utf-8")

    # Legitimate benchmark failure (rc=1 with valid JSON report -> returns rep cleanly & writes reward.json/reward.txt!)
    tr_fail = tmp_path / "trial_fail"
    (tr_fail / "verifier" / "submission_snapshot" / "app" / "output").mkdir(parents=True)
    rep_fail = dcs.grade_assembled_trial(
        trial_dir=tr_fail, task_id="s4-stress-demo", dataset_dir=dmb_root / "tasks_e2e_v2_stress",
        dmb_bin=fake_dmb_bin, skip_reproduce=True,
    )
    assert rep_fail["passed"] is False and rep_fail["overall_score"] == 0.25
    assert json.loads((tr_fail / "verifier" / "reward.json").read_text(encoding="utf-8"))["reward"] == 0.25
    assert (tr_fail / "verifier" / "reward.txt").read_text(encoding="utf-8").strip() == "0.250000"

    # Real grader crash (rc=2, no report -> raises RuntimeError!)
    tr_crash = tmp_path / "trial_crash"
    (tr_crash / "verifier" / "submission_snapshot" / "app" / "output").mkdir(parents=True)
    with pytest.raises(RuntimeError, match="v45 stress grader failed"):
        dcs.grade_assembled_trial(
            trial_dir=tr_crash, task_id="s4-stress-demo", dataset_dir=dmb_root / "tasks_e2e_v2_stress",
            dmb_bin=fake_dmb_bin, skip_reproduce=True,
        )


