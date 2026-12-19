"""Regression tests for v4.8.4 Phase-0 clean freeze:
1. `contracts.py` <-> `policy.py` parity (`unit_cost == 0.0`, `OverflowError` isolation, public API compatibility)
2. `calib_samplers.py` ordered unshuffled draw export (prevents split-R-hat collapse to ~1.0 on drifting chains)
3. `calibration_review` checkpoint resume fresh verification (Codex P0.11)
4. Architecture CI gate anti-gaming self-tests (Codex P1.6–P1.14)
"""
from __future__ import annotations

import ast
import copy
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from tests._arch_helpers import RATCHET_PATH, check_ratchet_monotonicity
from tests.test_arch_complexity_budgets import NEW_FILE_CEILINGS, count_long_code_lines, measure_source_metrics
from tests.test_arch_dag import check_full_graph_cycles, discover_v3_modules, extract_import_edges, module_layer
from tests.test_arch_no_zombie_features import find_live_config_attr_reads
from tests.test_arch_prompt_budgets import discover_template_uppercase_constants, find_live_prompt_loads_in_tree
from v3._verifier import calibration as cal_v
from v3._verifier import policy as policy_v
from v3.lib import calib, calib_samplers
from v3.lib.contracts import InterventionLeverSpec, load_intervention_contract
from v3.orchestrator import V3Config, V3Orchestrator


# ---------------------------------------------------------------------------
# 1. `contracts.py` <-> `policy.py` (P0.12 + P1.4 + P1.5)
# ---------------------------------------------------------------------------


def test_contracts_policy_zero_cost_overflow_isolation_and_api_compat(tmp_path: Path) -> None:
    # P1.4: Public InterventionLeverSpec backwards-compat kwargs & properties
    legacy_spec = InterventionLeverSpec(lever_id="L0", unit_cost_usd=15.0, max_people_per_unit=3.0)
    assert legacy_spec.unit_cost == pytest.approx(15.0)
    assert legacy_spec.unit_cost_usd == pytest.approx(15.0)
    assert legacy_spec.persons_per_billed_unit == pytest.approx(3.0)
    assert legacy_spec.max_people_per_unit == pytest.approx(3.0)

    # P0.12 + P1.5: zero-cost lever preserved; 401-digit int OverflowError isolated to its own lever
    app = tmp_path / "app_ic"
    app.mkdir()
    huge_int = "9" * 401
    (app / "intervention_contract.yaml").write_text(
        "study_phase: phase1_prospective\n"
        "interventions:\n"
        "  - lever_id: FreeBehavior\n"
        "    unit_cost: 0.0\n"
        "    persons_per_billed_unit: 1.0\n"
        "    specificity: 0.90\n"
        "  - lever_id: OverflowLever\n"
        f"    unit_cost: {huge_int}\n"
        "    persons_per_billed_unit: 0.0\n"
        "  - lever_id: HouseholdKit\n"
        "    unit_cost: '1,200'\n"
        "    persons_per_billed_unit: 4.0\n"
        "  - lever_id: HouseholdKit\n"
        "    unit_cost: 'N/A'\n"
        "  - lever_id: LegacyOnly\n"
        "    unit_cost_usd: 55.0\n"
        "    max_people_per_unit: 2.0\n",
        encoding="utf-8",
    )
    ic = load_intervention_contract(app)
    assert ic is not None
    assert ic.unit_cost("FreeBehavior") == pytest.approx(0.0)
    assert ic.unit_cost("OverflowLever") is None
    assert ic.persons_per_billed_unit("OverflowLever") is None
    # Comma-formatted `"1,200"` parses cleanly AND duplicate `'N/A'` record does NOT erase it in default OR strict mode!
    assert ic.unit_cost("HouseholdKit") == pytest.approx(1200.0)
    assert ic.persons_per_billed_unit("HouseholdKit") == pytest.approx(4.0)
    assert ic.unit_cost("LegacyOnly") == pytest.approx(55.0)
    assert ic.persons_per_billed_unit("LegacyOnly") == pytest.approx(2.0)
    d_free = ic.to_dict()["levers"]["FreeBehavior"]
    assert d_free["unit_cost"] == pytest.approx(0.0) and d_free["unit_cost_usd"] == pytest.approx(0.0)
    assert d_free["persons_per_billed_unit"] == pytest.approx(1.0) and d_free["max_people_per_unit"] == pytest.approx(1.0)

    # Policy extractor preserves `unit_cost: 0.0`, parses `"1,200"`, isolates OverflowError, excludes ppu <= 0,
    # ignores legacy-only, and preserves earlier valid HouseholdKit constraint on duplicate `'N/A'` record!
    ppu, uc, sp = policy_v._load_intervention_contract_constraints(app)
    assert uc["freebehavior"] == pytest.approx(0.0)
    assert uc["householdkit"] == pytest.approx(1200.0)
    assert "overflowlever" not in uc and "overflowlever" not in ppu
    assert "legacyonly" not in uc and "legacyonly" not in ppu
    assert ppu["freebehavior"] == pytest.approx(1.0)
    assert ppu["householdkit"] == pytest.approx(4.0)
    assert sp["freebehavior"] == pytest.approx(0.90)

    # Verify locked `unit_cost: 0.0` blocks BOTH explicit nonzero `unit_cost: 10.0` AND omitted unit_cost with
    # 500 billed units + $5,000 reported/scenario cost (downstream zero-cost reconciliation)!
    hard_z: list[str] = []
    policy_v.audit_lever_flow_map(
        {
            "FreeBehavior": {
                "in_frozen_engine": True,
                "target_population": "cohort",
                "treated_flow": 500.0,
                "billed_flow": 500.0,
                "unit_cost": 10.0,
                "spillover_audited": True,
                "spillover_derivation": "direct",
            }
        },
        "sensitivity.json",
        hard_z,
        [],
        {},
        contract_ppu_limits=ppu,
        contract_unit_costs=uc,
        contract_specificities=sp,
    )
    assert any("TREATED_BILLED_MISMATCH" in h and "unit_cost" in h for h in hard_z), hard_z

    hard_z0: list[str] = []
    policy_v.audit_lever_flow_map(
        {
            "FreeBehavior": {
                "in_frozen_engine": True,
                "target_population": "cohort",
                "treated_flow": 500.0,
                "billed_flow": 500.0,
                "reported_incremental_intervention_cost": 5000.0,
                "spillover_audited": True,
                "spillover_derivation": "direct",
            }
        },
        "sensitivity.json",
        hard_z0,
        [],
        {},
        scenario_program_costs={"freebehavior": [{"metric": "intervention_cost", "value": 5000.0, "discounted": False}]},
        contract_ppu_limits=ppu,
        contract_unit_costs=uc,
        contract_specificities=sp,
    )
    assert any("TREATED_BILLED_MISMATCH" in h and "reported_incremental_intervention_cost" in h for h in hard_z0), hard_z0
    assert any("TREATED_BILLED_MISMATCH" in h and "scenarios.csv" in h for h in hard_z0), hard_z0


# ---------------------------------------------------------------------------
# 2. `calib_samplers.py` ordered unshuffled draw export (Zone B fix)
# ---------------------------------------------------------------------------


def _split_rhat_by_ids(values: np.ndarray, ids: np.ndarray) -> float:
    chains: list[list[float]] = []
    for cid in sorted(set(int(x) for x in ids)):
        seq = values[ids == cid]
        if seq.size >= 10:
            chains.append(seq.tolist())
    assert len(chains) >= 2
    rhat = cal_v._compute_split_rhat_1d(chains)
    assert rhat is not None
    return float(rhat)


def test_calib_samplers_ordered_draw_export_preserves_drifting_chain_rhat() -> None:
    # Synthetic non-stationary drifting chains: shape (S_kept=80, n_groups=2, n_ch=4, d=1)
    S_kept, n_groups, n_ch, d = 80, 2, 4, 1
    rng = np.random.default_rng(123)
    t_axis = np.linspace(-6.0, 6.0, S_kept)[:, None, None, None]
    post_Z = np.broadcast_to(t_axis, (S_kept, n_groups, n_ch, d)).copy()
    post_Z += rng.normal(0.0, 0.15, size=post_Z.shape)

    Z_ord, grp_ord, wk_ord = calib_samplers._select_ordered_chain_draws(post_Z, 400, rng)
    assert Z_ord.shape == (400, 1)
    rhat_ord_grp = _split_rhat_by_ids(Z_ord[:, 0], grp_ord)
    rhat_ord_wk = _split_rhat_by_ids(Z_ord[:, 0], wk_ord)
    assert rhat_ord_grp > 1.80, f"Ordered export must preserve high split-R-hat on drifting chains, got {rhat_ord_grp}"
    assert rhat_ord_wk > 1.80, f"Ordered export must preserve high per-walker split-R-hat, got {rhat_ord_wk}"

    # Codex P1 #1: 80 sweeps x 2 groups x 12 walkers with n_out=24 (q=1 per walker!) MUST retain high split-R-hat (>1.5),
    # whereas deterministic midpoint linspace previously collapsed it to 1.00!
    post_Z_q1 = np.broadcast_to(np.linspace(-6.0, 6.0, 80)[:, None, None, None], (80, 2, 12, 1)).copy()
    post_Z_q1 += rng.normal(0.0, 0.15, size=post_Z_q1.shape)
    Z_q1, grp_q1, _ = calib_samplers._select_ordered_chain_draws(post_Z_q1, 24, np.random.default_rng(77))
    assert Z_q1.shape == (24, 1)
    rhat_q1 = _split_rhat_by_ids(Z_q1[:, 0], grp_q1)
    assert rhat_q1 > 1.50, f"q=1 per walker must sample across full sweep range & sort chronologically, got R-hat={rhat_q1}"

    # Codex P1 #2: Scarce-walker finite redistribution avoids unnecessary duplicates when group finite capacity >= group_quota
    post_Z_sc = np.arange(120, dtype=float).reshape(30, 1, 4, 1)
    fin_sc = np.zeros((30, 1, 4), dtype=bool)
    fin_sc[:2, 0, 0] = True   # walker 0 has only 2 finite draws
    fin_sc[:, 0, 1:] = True   # walkers 1..3 have 30 finite draws each (total finite = 92 >= 40)
    Z_sc, _, _ = calib_samplers._select_ordered_chain_draws(post_Z_sc, 40, np.random.default_rng(5), fin_mask=fin_sc)
    assert Z_sc.shape == (40, 1)
    assert np.unique(Z_sc, axis=0).shape[0] == 40, "Expected 0 duplicate draws when global finite capacity >= n_out"

    # Contrast: old rng.choice random permutation collapses split-R-hat to ~1.0!
    perm = rng.permutation(len(Z_ord))
    rhat_shuf = _split_rhat_by_ids(Z_ord[perm, 0], grp_ord[perm])
    assert rhat_shuf < 1.05, f"Sanity check: shuffling collapses R-hat, got {rhat_shuf}"

    # End-to-end check on waste_free_smc_mcmc & surrogate_smc_calib with separated bimodal target + tiny sweeps:
    # exported posterior_draws + posterior_chain_ids must remain grouped cleanly in chronological blocks
    priors = [calib.PriorSpec("x", "normal", 0.0, 4.0)]

    def bimodal_ll(draws: dict[str, np.ndarray]) -> np.ndarray:
        x = np.asarray(draws["x"], dtype=float)
        # Two sharp separated modes at -6 and +6 so short chains stay separated / high R-hat
        return np.logaddexp(-0.5 * ((x - 6.0) / 0.25) ** 2, -0.5 * ((x + 6.0) / 0.25) ** 2)

    wf = calib_samplers.waste_free_smc_mcmc(
        bimodal_ll,
        priors,
        n_clouds=2,
        n_smc_anc=8,
        p_smc_steps=2,
        n_chains_per_cloud=4,
        total_eval_budget=480,
        warmup_sweeps=4,
        n_post=160,
        seed=7,
    )
    assert wf["degenerate"] is False
    cids_wf = np.asarray(wf["posterior_chain_ids"], dtype=int)
    # Chronological per-group export emits contiguous group blocks [0,0,...,1,1,...], NEVER random interleaving
    assert np.all(np.diff(cids_wf) >= 0), "waste_free_smc_mcmc must export contiguous per-group blocks, not shuffled"

    # End-to-end check on surrogate_smc_calib (monkeypatching _sample_surrogate_mcmc with drifting trajectories
    # proves surrogate_smc_calib preserves high split-R-hat end-to-end without random shuffling!)
    orig_ssm = calib_samplers._sample_surrogate_mcmc

    def _drifting_ssm(*args: Any, **kwargs: Any) -> dict[str, Any]:
        res = orig_ssm(*args, **kwargs)
        p_z = res["post_Z"]
        if p_z.size > 0:
            s_len = p_z.shape[0]
            drift = np.linspace(-5.0, 5.0, s_len)[:, None, None, None]
            drifted = np.broadcast_to(drift, p_z.shape).copy() + np.random.default_rng(11).normal(0.0, 0.1, p_z.shape)
            res["post_Z"] = drifted
            res["Z_flat"] = drifted.reshape(-1, drifted.shape[-1])
        return res

    calib_samplers._sample_surrogate_mcmc = _drifting_ssm  # type: ignore[assignment]
    try:
        sr = calib_samplers.surrogate_smc_calib(
            lambda d: -0.5 * (np.asarray(d["x"], dtype=float) ** 2),
            priors,
            n_smc_anc=12,
            p_smc_steps=2,
            smc_max_evals=120,
            n_active_waves=0,
            n_groups=2,
            chains_per_group=4,
            ram_sweeps=48,
            ram_burn=8,
            n_verify=8,
            n_post=160,
            seed=19,
        )
    finally:
        calib_samplers._sample_surrogate_mcmc = orig_ssm  # type: ignore[assignment]

    assert sr["degenerate"] is False
    x_sr = np.asarray(sr["posterior_draws"]["x"], dtype=float)
    x_pool = np.asarray(sr["all_draws"]["x"], dtype=float)
    cids_sr = np.asarray(sr["posterior_chain_ids"], dtype=int)
    assert np.all(np.diff(cids_sr) >= 0), "surrogate_smc_calib must export contiguous per-group blocks, not shuffled"
    assert _split_rhat_by_ids(x_sr, cids_sr) > 1.80
    # Codex P1 #3: 100% of surrogate_smc_calib exported posterior rows MUST belong to the retained verification pool (`all_draws`)
    pool_set = {round(float(v), 12) for v in x_pool}
    assert all(round(float(v), 12) in pool_set for v in x_sr), "Exported posterior draw outside retained surrogate verification pool"


# ---------------------------------------------------------------------------
# 3. `calibration_review` checkpoint resume fresh verification (Codex P0.11)
# ---------------------------------------------------------------------------


def test_calibration_review_resume_re_runs_fresh_verification_and_blocks_stale_pass(tmp_path: Path) -> None:
    app, logs, state = tmp_path / "app", tmp_path / "logs", tmp_path / "state"
    commission = "Evaluate policy intervention A vs baseline."

    def _builder(*, tag: str, **_: Any) -> dict[str, Any]:
        (app / "data_collected").mkdir(parents=True, exist_ok=True)
        (app / "model").mkdir(parents=True, exist_ok=True)
        (app / "output").mkdir(parents=True, exist_ok=True)
        if tag == "stage1_acquire_eda":
            (app / "decision_contract.yaml").write_text("question: Test\n", encoding="utf-8")
        elif tag == "stage15_physics_memo":
            (app / "model" / "physics_memo.md").write_text("# Memo\n", encoding="utf-8")
        elif tag == "stage2a_model_calibrate":
            (app / "model" / "fit.py").write_text("x = 1\n", encoding="utf-8")
            (app / "output" / "calibration.json").write_text(json.dumps({"sampler": {"ess": 600, "rhat_max": 1.01}}), encoding="utf-8")
        elif tag == "stage5_blocked_diagnostic_report":
            txt = "# BLOCKED — DO NOT USE FOR POLICY DECISION\n\nSummary.\n"
            (app / "output" / "publication_brief.md").write_text(txt, encoding="utf-8")
            (app / "output" / "report.md").write_text(txt, encoding="utf-8")
        return {"rc": 0, "timed_out": False, "cost_usd": 0.1, "final_text": "ok"}

    def _critic(**_: Any) -> dict[str, Any]:
        return {"rc": 0, "timed_out": False, "cost_usd": 0.05, "final_text": '{"verdict":"PASS","summary":"ok","critical_issues":[]}'}

    # Phase A: Create `calibration_review` checkpoint under an obsolete passing verifier
    meta_ckpt = V3Orchestrator(
        V3Config(
            app_dir=app, log_dir=logs, state_dir=state, mode="standard",
            consortium_boxloop=False, enable_stage125_gate=False, enable_holdout_seal=False,
            max_cal_repairs=0, stop_after="calibration_review",
        ),
        builder_runner=_builder,
        critic_runner=_critic,
        verify_runner=lambda **kw: {"stage": kw["stage"], "ok": True, "hard_failures": [], "hard_codes": [], "metrics": {}},
    ).run(commission)
    assert meta_ckpt["status"] == "stopped_after_calibration_review"

    # Phase B: Resume from `calibration_review` with a stricter verifier catching CONV_RHAT -> MUST call verify_runner & BLOCK!
    resume_verify_stages: list[str] = []

    def _strict_verify(*, app_dir: Path, stage: str) -> dict[str, Any]:
        resume_verify_stages.append(stage)
        return {
            "stage": stage,
            "ok": False,
            "hard_failures": ["non-converged posterior chains: max R-hat=1.80 (>1.20)"],
            "hard_codes": ["CONV_RHAT"],
            "metrics": {"posterior_rhat": 1.80},
        }

    meta_resumed = V3Orchestrator(
        V3Config(
            app_dir=app, log_dir=logs, state_dir=state, mode="standard",
            consortium_boxloop=False, enable_stage125_gate=False, enable_holdout_seal=False,
            max_cal_repairs=0, resume_from="calibration_review",
        ),
        builder_runner=_builder,
        critic_runner=_critic,
        verify_runner=_strict_verify,
    ).run(commission)
    assert "cal" in resume_verify_stages, f"Expected fresh cal verification on calibration_review resume, got {resume_verify_stages}"
    assert meta_resumed["status"] == "blocked_calibration", meta_resumed["status"]


# ---------------------------------------------------------------------------
# 4. Architecture Gate Anti-Gaming Self-Tests (Codex P1.6–P1.14)
# ---------------------------------------------------------------------------


def test_architecture_gates_catch_codex_adversarial_loopholes(tmp_path: Path) -> None:
    # P1.6: Lambda CC/args and comprehension generator loops
    m_lam = measure_source_metrics("g = lambda a, b, c, d, e, f, g, h: " + " or ".join(["a"] * 26) + "\n")
    assert m_lam["max_fn_args"] == 8 > NEW_FILE_CEILINGS["max_fn_args"]
    assert m_lam["max_fn_cc"] >= 26 > NEW_FILE_CEILINGS["max_fn_cc"]
    m_comp = measure_source_metrics("def h(xs):\n    return [1 " + " ".join(f"for i{k} in xs" for k in range(25)) + "]\n")
    assert m_comp["max_fn_cc"] >= 26 > NEW_FILE_CEILINGS["max_fn_cc"]

    # P1.7: Long executable prefix/suffix on multiline string OR multiline f-string boundary line
    assert count_long_code_lines("x = " + ("1 + " * 40) + 'len("""\nstr\n""")\n') == 1
    assert count_long_code_lines('s = """\nstr\n""" + ' + ("'a' + " * 30) + "'b'\n") == 1
    assert count_long_code_lines('s = f"""\n' + ("prose " * 35) + '\n{x}\n"""\n') == 0
    assert count_long_code_lines("x = " + ("1 + " * 40) + 'len(f"""\n{y}\n""")\n') == 1

    # P1.8 + P1.14: Ratchet monotonicity rejects expiry extension, cyclic-edge smuggling, new_prompt_ceilings & new grandfathered prompts
    curr = json.loads(RATCHET_PATH.read_text(encoding="utf-8"))
    bad_exp = copy.deepcopy(curr)
    bad_exp["experimental_flag_expiry"]["enable_stage125_gate"] = [5, 0]
    assert check_ratchet_monotonicity(curr, bad_exp), "Expected monotonicity check to reject silent expiry extension"

    bad_cyc = copy.deepcopy(curr)
    bad_cyc["dag_baseline_cyclic_edges"].append(["v3.brief_format", "v3.snapshots"])
    assert check_ratchet_monotonicity(curr, bad_cyc), "Expected monotonicity check to reject smuggled cyclic edge"

    bad_pnc = copy.deepcopy(curr)
    bad_pnc["prompt_budgets"]["new_prompt_ceilings"]["bytes"] = 9999
    assert check_ratchet_monotonicity(curr, bad_pnc), "Expected monotonicity check to reject loosened new_prompt_ceilings"

    # P1.10: Dynamically pick live upward debt edge and inject reverse edge -> MUST FAIL full-graph cycle check!
    mods = discover_v3_modules()
    all_nodes = set(mods)
    edges_probe = {u: set(vs) for u, vs in extract_import_edges(mods).items()}
    upward = [(u, v) for u, v in curr["dag_debt_edges"] if u in all_nodes and v in all_nodes and module_layer(u) < module_layer(v)]
    if upward:
        src_u, dst_v = upward[0]
        edges_probe.setdefault(dst_v, set()).add(src_u)
    else:
        edges_probe.setdefault("v3.orchestrator", set()).add("v3.cli")
        edges_probe.setdefault("v3.cli", set()).add("v3.orchestrator")
    fg_reg, _ = check_full_graph_cycles(
        all_nodes,
        edges_probe,
        [sorted(c) for c in curr["dag_baseline_sccs"]],
        {(u, v) for u, v in curr["dag_baseline_cyclic_edges"]},
    )
    assert fg_reg, "Expected full-graph cycle detection to catch debt-assisted cycle"

    # P1.12: Unused import, unrelated assign, and `if False:` do NOT satisfy prompt orphan check
    assert "ORPHAN_PROMPT" not in find_live_prompt_loads_in_tree(ast.parse("from v3.prompts import ORPHAN_PROMPT\n"))
    assert "ORPHAN_PROMPT" not in find_live_prompt_loads_in_tree(ast.parse("ORPHAN_PROMPT = 12\nprint(ORPHAN_PROMPT)\n"))
    assert "ORPHAN_PROMPT" not in find_live_prompt_loads_in_tree(ast.parse("from v3.prompts import ORPHAN_PROMPT\nif False:\n    print(ORPHAN_PROMPT)\n"))
    pub_ann, _ = discover_template_uppercase_constants(ast.parse('ANN_PROMPT: str = "body"\n'))
    assert pub_ann == ["ANN_PROMPT"]

    # P1.14: Dead V3Config flag with zero runtime attribute reads caught by liveness helper
    pkg = tmp_path / "v3"
    pkg.mkdir()
    (pkg / "m.py").write_text("class Cfg:\n    dead_toggle: bool = False\n", encoding="utf-8")
    assert "dead_toggle" not in find_live_config_attr_reads(pkg)
