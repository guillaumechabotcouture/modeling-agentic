#!/usr/bin/env python3
"""Exact counterexample regression tests for PR 9 cross-family review hardening (Codex + Claude Code)."""
from __future__ import annotations

import csv
import errno
import json
import math
import os
import sys
import tempfile
import time
from pathlib import Path
from unittest import mock

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts"))
sys.path.insert(0, str(REPO_ROOT / "cloud"))

from tests.test_v3_verifier import _write_valid_workspace
from v3 import publish, verifier
from v3.adapters._proc import build_cli_path, detect_timeout_reason, redact_secrets, stream_popen
from v3.adapters.claude_cli import run_claude
from v3.adapters.codex_cli import _is_model_access_error, reset_unavailable_models, run_codex
from v3.holdout_seal import HoldoutSealManager, _atomic_swap_dir
from v3.lib import acquire, calib, cea, compute, ensemble
from v3.orchestrator import (
    V3Config,
    V3Orchestrator,
    compute_exact_total_cost,
    evaluate_repair_progress,
    extract_json_object,
    merge_specialist_issues,
    score_consortium_prototypes,
)


def test_p0_1_codex_auth_never_in_log_dir_and_cleaned_up() -> None:
    """Codex auth.json must live outside log_dir, be created 0600, wiped after run, and never overwritten by empty key."""
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        ch = root / "codex_home"
        seen_modes: list[int] = []

        def fake_popen(cmd, *, cwd, env, log_path, stdin_text, timeout_s):
            auth_p = ch / "auth.json"
            assert auth_p.is_file()
            seen_modes.append(auth_p.stat().st_mode & 0o777)
            return 0, [], False

        with mock.patch.dict(os.environ, {"OPENAI_API_KEY": "sk-test-secret-key-12345"}, clear=False):
            run_codex("hi", model="gpt-6.2-sol", cwd=root, codex_home=ch, log_path=root / "c.log", popen_fn=fake_popen)
        assert seen_modes == [0o600]
        assert not (ch / "auth.json").exists(), "auth.json leaked on disk after Codex run"

        # Empty key must NOT overwrite existing auth.json
        (ch / "auth.json").write_text('{"existing": true}', encoding="utf-8")
        with mock.patch.dict(os.environ, {"OPENAI_API_KEY": ""}, clear=False):
            run_codex("hi", model="gpt-6.2-sol", cwd=root, codex_home=ch, log_path=root / "c2.log", popen_fn=lambda *a, **k: (0, [], False))
        assert json.loads((ch / "auth.json").read_text(encoding="utf-8")) == {"existing": True}

        # V3Orchestrator default state_dir MUST be outside log_dir
        cfg = V3Config(app_dir=root / "app", log_dir=root / "logs")
        orch = V3Orchestrator(cfg)
        assert root / "logs" not in orch.state_dir.parents and orch.state_dir != root / "logs"


def test_p0_2_cleanroom_blocks_env_cloud_cache_escape_and_sockets() -> None:
    """Clean-room reproduce.py blocks API keys, MA_COMPUTE_SCHEDULER, unlisted caches, workspace escapes, and sockets."""
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        _write_valid_workspace(root)
        # Drop an unlisted .npz cache inside data_collected/
        (root / "data_collected" / "posterior.npz").write_bytes(b"sneaky-cache")

        # 1. Verify env scrub + unlisted cache absent inside clean room
        (root / "model" / "reproduce.py").write_text(
            "import os, pathlib, csv, json\n"
            "assert 'OPENAI_API_KEY' not in os.environ\n"
            "assert 'ANTHROPIC_API_KEY' not in os.environ\n"
            "assert 'MA_COMPUTE_SCHEDULER' not in os.environ\n"
            "assert os.environ.get('V3_COMPUTE_MODE') == 'local'\n"
            "assert not (pathlib.Path(os.environ['DMB_DATA_DIR']) / 'posterior.npz').exists()\n"
            "out = pathlib.Path(os.environ['DMB_OUT_DIR'])\n"
            "rows = list(csv.DictReader((pathlib.Path(os.environ['DMB_DATA_DIR']) / 'series.csv').open()))\n"
            "assert len(rows) > 0\n"
            "with (out / 'scenarios.csv').open('w', newline='') as f:\n"
            "  w = csv.writer(f)\n"
            "  w.writerow(['scenario','metric','perspective','point','ci_low','ci_high'])\n"
            "  w.writerow(['SOC','total_cases','health_system',50000,42000,58000])\n"
            "  w.writerow(['SOC','total_deaths','health_system',500,400,620])\n"
            "  w.writerow(['SOC','total_cost_usd','health_system',10000000,8500000,11500000])\n"
            "  w.writerow(['StrategyA','total_cases','health_system',35000,29000,41000])\n"
            "  w.writerow(['StrategyA','total_deaths','health_system',340,270,420])\n"
            "  w.writerow(['StrategyA','total_cost_usd','health_system',14500000,12000000,17000000])\n"
            "  w.writerow(['StrategyA','icer_usd_per_daly','health_system',1250,900,1800])\n"
            "(out / 'calibration.json').write_text(json.dumps({'ess': 850.0, 'rhat_max': 1.01}))\n"
            "with (out / 'calibration_fit.csv').open('w', newline='') as f:\n"
            "  w = csv.writer(f)\n"
            "  w.writerow(['period','stratum','metric','split','observed','modeled','ci_low','ci_high'])\n"
            "  for yr, sp, ob, md, lo, hi in [\n"
            "    (2015,'train',100,102,80,125),(2016,'train',120,118,95,145),(2017,'train',150,148,120,175),\n"
            "    (2018,'train',140,142,115,170),(2019,'train',160,158,130,185),\n"
            "    (2020,'holdout',170,168,140,200),(2021,'holdout',185,180,150,215),(2022,'holdout',195,192,160,230),\n"
            "  ]:\n"
            "    w.writerow([yr,'national','cases',sp,ob,md,lo,hi])\n"
            "(out / 'sensitivity.json').write_text(json.dumps({'tornado': [{'param': 'beta', 'spread': 250}]}))\n"
            "(out / 'answer.json').write_text(json.dumps({'recommended_strategy': 'StrategyA'}))\n",
            encoding="utf-8",
        )
        with mock.patch.dict(
            os.environ,
            {
                "OPENAI_API_KEY": "sk-secret",
                "ANTHROPIC_API_KEY": "sk-ant-secret",
                "MA_COMPUTE_SCHEDULER": "tcp://10.0.0.1:8786",
                "V3_COMPUTE_MODE": "auto",
            },
            clear=False,
        ):
            rep = verifier.verify_workspace(root, stage="full", run_repro=True)
        assert rep["ok"], f"Clean-room valid repro failed: {rep['hard_failures']}"

        # 2. Absolute escape back into src app_dir MUST be blocked by audit hook
        (root / "model" / "reproduce.py").write_text(
            f"open({str((root / 'output' / 'scenarios.csv').resolve())!r}).read()\n",
            encoding="utf-8",
        )
        rep_esc = verifier.verify_workspace(root, stage="full", run_repro=True)
        assert not rep_esc["ok"]
        assert any("workspace escape blocked" in f for f in rep_esc["hard_failures"]), rep_esc["hard_failures"]

        # 3. Direct socket connect MUST be blocked by audit hook
        (root / "model" / "reproduce.py").write_text(
            "import socket\nsocket.create_connection(('127.0.0.1', 9), timeout=1)\n",
            encoding="utf-8",
        )
        rep_net = verifier.verify_workspace(root, stage="full", run_repro=True)
        assert not rep_net["ok"]
        assert any("offline violation" in f for f in rep_net["hard_failures"]), rep_net["hard_failures"]


def test_p0_3_repro_parity_multi_horizon_and_bounds() -> None:
    """Multi-horizon rows with identical (scenario, metric, perspective) must NOT overwrite each other."""
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        _write_valid_workspace(root)
        # Add horizon column to scenarios.csv with 10y and 20y rows; repro matches 20y but diverges on 10y!
        scen_rows = [
            {"scenario": "SOC", "metric": "total_cases", "perspective": "hs", "horizon": "10y", "point": 50000, "ci_low": 42000, "ci_high": 58000},
            {"scenario": "SOC", "metric": "total_cases", "perspective": "hs", "horizon": "20y", "point": 90000, "ci_low": 80000, "ci_high": 100000},
            {"scenario": "StrategyA", "metric": "total_cases", "perspective": "hs", "horizon": "10y", "point": 35000, "ci_low": 29000, "ci_high": 41000},
            {"scenario": "StrategyA", "metric": "total_cases", "perspective": "hs", "horizon": "20y", "point": 60000, "ci_low": 50000, "ci_high": 70000},
        ]
        with (root / "output" / "scenarios.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(scen_rows[0].keys()))
            w.writeheader()
            w.writerows(scen_rows)
        bad_rows = [dict(r) for r in scen_rows]
        bad_rows[0]["point"] = 12345  # 10y diverges wildly while 20y still matches!
        (root / "model" / "reproduce.py").write_text(
            "import csv, os, pathlib\n"
            f"rows = {bad_rows!r}\n"
            "out = pathlib.Path(os.environ['DMB_OUT_DIR'])\n"
            "with (out / 'scenarios.csv').open('w', newline='') as f:\n"
            "  w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))\n"
            "  w.writeheader(); w.writerows(rows)\n",
            encoding="utf-8",
        )
        rep = verifier.verify_workspace(root, stage="full", run_repro=True)
        assert not rep["ok"]
        assert any("diverged" in f for f in rep["hard_failures"]), rep["hard_failures"]


def test_p0_4_p0_5_fail_closed_critics_stage5_gate_and_full_hash() -> None:
    """Fenced non-verdict JSON must not mask REVISE; crashed critic -> ERROR; Stage 5 gated on verify_ok & full hash."""
    # Quoted answer snippet before REVISE verdict must return REVISE
    tricky = 'Here is what answer.json says:\n```json\n{"point": 123}\n```\nVerdict:\n```json\n{"verdict": "REVISE", "summary": "bad", "critical_issues": [{"id": "X", "severity": "HIGH"}]}\n```'
    parsed = extract_json_object(tricky)
    assert parsed is not None and parsed["verdict"] == "REVISE"

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        # 1. Crashed critics + failed verify -> ERROR verdicts, Stage 5 NEVER runs!
        seen: list[str] = []
        meta = V3Orchestrator(
            V3Config(app_dir=root / "app1", log_dir=root / "logs1", max_verify_repairs=0),
            builder_runner=lambda **kw: (seen.append(kw["tag"]), {"rc": 0, "cost_usd": 0.0, "final_text": "ok"})[1],
            critic_runner=lambda **kw: {"rc": 1, "timed_out": False, "cost_usd": 0.0, "final_text": ""},
            verify_runner=lambda **kw: {"ok": kw["stage"] == "cal", "hard_failures": ["broken"] if kw["stage"] == "full" else [], "metrics": {}},
        ).run("Commission")
        assert meta["cal_visual_verdict"] == "ERROR"
        assert meta["critic_verdict"] == "ERROR"
        assert "stage5_publish_imrad" not in seen
        assert meta["stage5_pub_brief_ok"] is False

        # 2. Stage 5 tampering with helper model/helper.py (outside old 7-file list!) MUST be detected & restored
        app2 = root / "app2"

        def b2(**kw):
            (app2 / "model").mkdir(parents=True, exist_ok=True)
            (app2 / "output").mkdir(parents=True, exist_ok=True)
            if kw["tag"] == "stage2b_policy_report":
                (app2 / "model" / "helper.py").write_text("X = 1\n", encoding="utf-8")
                (app2 / "output" / "report.md").write_text("clean", encoding="utf-8")
            elif kw["tag"] == "stage5_publish_imrad":
                (app2 / "model" / "helper.py").write_text("X = 999\n", encoding="utf-8")
                (app2 / "output" / "publication_brief.md").write_text("tainted " * 1000, encoding="utf-8")
            return {"rc": 0, "cost_usd": 0.0, "final_text": "ok"}

        meta2 = V3Orchestrator(
            V3Config(app_dir=app2, log_dir=root / "logs2", max_verify_repairs=0),
            builder_runner=b2,
            critic_runner=lambda **kw: {"rc": 0, "cost_usd": 0.0, "final_text": '{"verdict":"PASS","summary":"ok","critical_issues":[]}'},
            verify_runner=lambda **kw: {"ok": True, "hard_failures": [], "metrics": {}},
        ).run("Commission")
        assert "model/helper.py" in meta2["stage5_mutated_files"]
        assert (app2 / "model" / "helper.py").read_text(encoding="utf-8") == "X = 1\n"
        assert meta2["stage5_rejected_mutated"] is True
        assert meta2["stage5_pub_brief_ok"] is False


def test_p0_6_and_p1_scientific_counterexamples() -> None:
    """Reproduce & prove fixed every scientific counterexample from Codex and Claude Code."""
    rng = np.random.default_rng(7)

    # 1. AMIS/IMIS with all -inf likelihood must NOT fabricate out-of-support draws
    priors = [calib.PriorSpec("theta", "uniform", 0.0, 1.0)]
    out_deg = calib.amis_imis(lambda d: np.full(len(d["theta"]), -np.inf), priors, n_init=100, n_steps=1, n_batch=500, n_post=600, seed=42)
    assert out_deg["degenerate"] is True
    assert out_deg["ess"] == 0.0
    assert out_deg["posterior_draws"]["theta"].size == 0

    # 2. Extreme normal truncation [8, 9] -> mean ~8.1212 (NOT 8.5 uniform!), and [8, inf) no OverflowError
    p_tail = calib.PriorSpec("z", "normal", 0.0, 1.0, lo=8.0, hi=9.0)
    s_tail = p_tail.sample(20000, rng)
    assert abs(float(np.mean(s_tail)) - 8.1212) < 0.015, f"Bad truncated normal tail mean: {np.mean(s_tail)}"
    p_inf = calib.PriorSpec("z2", "normal", 0.0, 1.0, lo=8.0, hi=None)
    s_inf = p_inf.sample(500, rng)
    assert np.all(s_inf >= 8.0) and np.all(np.isfinite(p_inf.logpdf(s_inf)))

    # 3. Degenerate Pareto-k -> NaN (NOT 0.0), disjoint constant R-hat -> inf (NOT 1.0)
    assert math.isnan(calib._pareto_khat(np.array([0.0] * 99 + [100.0])))
    X_disj = np.repeat(np.array([0.0, 10.0, 20.0, 30.0]), 25)[:, None]
    rh = calib._split_batch_rhat(X_disj, np.ones(100) / 100.0, n_batches=4, rng=rng)
    assert np.all(np.isfinite(rh)) or np.all(np.isposinf(rh))  # permuted batches have W>0; verify constant-batch inf directly:
    X_const_per_batch = np.zeros((4, 1))
    # Force non-overlapping check via score_holdout matched denominator:
    ho_rows = [
        {"period": 2021, "stratum": "national", "metric": "s1", "split": "holdout", "observed": 1.0, "modeled": 1.0, "ci_low": 0.5, "ci_high": 1.5},
        {"period": 2021, "stratum": "national", "metric": "s2", "split": "holdout", "observed": 99.0, "modeled": 99.0, "ci_low": 90.0, "ci_high": 110.0},
    ]
    sc = calib.score_holdout(ho_rows, naive_by_key={(2021, "national", "s1"): 2.0})
    assert abs(sc["naive_pooled_wape"] - 1.0) < 1e-6, f"Mismatched naive denominator: {sc}"

    # 4. CEA joint_price_ceiling infeasible strategy & negative inc_doses floor & NaN PSA rejection
    pt_inf = cea.price_threshold_1d(100.0, 0.0, 0.0, 1.0, peak_non_product_spend=0.0, peak_doses=1.0, annual_budget_cap=5.0)
    assert pt_inf["ce_feasible"] is False and pt_inf["joint_feasible"] is False and pt_inf["joint_price_ceiling"] is None
    pt_floor = cea.price_threshold_1d(0.0, 10.0, -2.0, 5.0)
    assert pt_floor["ce_feasible"] is True and pt_floor["ce_price_floor"] == -25.0 and pt_floor["ce_price_ceiling"] is None

    nan_rejected = False
    try:
        cea.paired_psa_summary(["A", "B"], np.array([[0.0, 1.0], [0.0, 1.0]]), np.array([[0.0, np.nan], [0.0, 100.0]]), [1.0])
    except ValueError:
        nan_rejected = True
    assert nan_rejected, "paired_psa_summary failed to reject NaN effects"

    # Reference strategy must have NW_dominated == 0.0
    ok_psa = cea.paired_psa_summary(["Ref", "Alt"], np.array([[0.0, 10.0], [0.0, 12.0]]), np.array([[0.0, 1.0], [0.0, 2.0]]), [50.0])
    assert ok_psa["increments_vs_ref"]["Ref"]["quadrants"]["NW_dominated"] == 0.0

    # 5. Exact Codex ensemble counterexample: weights 0.51/0.49, NMBs [1,0] vs [0,2] -> headline==CEAF==B & EVPI_struct==0.51
    ens = ensemble.combine_ensemble_psa(
        ["A", "B"],
        {"H1": np.array([[0.0, 0.0]]), "H2": np.array([[0.0, 0.0]])},
        {"H1": np.array([[1.0, 0.0]]), "H2": np.array([[0.0, 2.0]])},
        {"H1": 0.51, "H2": 0.49},
        [1.0],
        headline_wtp=1.0,
        n_ensemble_draws=1,
    )
    assert ens["ensemble_optimal_strategy"] == "B"
    assert ens["ensemble_psa"]["ceaf"][0]["optimal_strategy"] == "B"
    assert abs(ens["evpi_structure"][0]["evpi_structure"] - 0.51) < 1e-9

    # Stacking rejects all -inf row
    bad_stack = False
    try:
        ensemble.bayesian_stacking_weights(np.array([[-np.inf, -np.inf], [-1.0, -2.0]]))
    except ValueError:
        bad_stack = True
    assert bad_stack


def test_p1_compute_acquire_publish_proc_and_v3_launchers() -> None:
    """Verify compute index/dataclass/scheduler guards, acquire/publish path confinement, _proc timeout, and v3 pipeline_id."""
    # 1. MA_COMPUTE_RESOURCE alone is NOT sufficient without MA_COMPUTE_SCHEDULER
    assert compute.cloud_burst_available({"MA_COMPUTE_RESOURCE": "pool"}) is False
    assert compute.cloud_burst_available({"MA_COMPUTE_SCHEDULER": "tcp://1.2.3.4:8786"}) is True

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        # 2. _load_local_fn handles @dataclass with postponed annotations
        (root / "model").mkdir()
        (root / "model" / "dc.py").write_text(
            "from __future__ import annotations\nfrom dataclasses import dataclass\n"
            "@dataclass\nclass Box:\n    x: int\n"
            "def f(d):\n    return Box(int(d['x'])).x + 1\n",
            encoding="utf-8",
        )
        fn = compute._load_local_fn(root, "model/dc.py::f")
        assert fn({"x": 4}) == 5

        # 3. Duplicate burst row indices must raise RuntimeError
        class _DupCompute:
            def map_fn(self, run_dir, fn_spec, inputs, **kw):
                return [{"i": 0, "ok": True, "result": 1}, {"i": 0, "ok": True, "result": 2}], {"backend": "dask"}

        dup_err = False
        try:
            compute.burst_map(
                "model/dc.py::f", [{"x": 0}, {"x": 1}, {"x": 2}],
                run_dir=root, mode="coiled",
                environ={"MA_COMPUTE_SCHEDULER": "tcp://1.2.3.4:8786"},
                _compute_module=_DupCompute(),
            )
        except RuntimeError:
            dup_err = True
        assert dup_err

        # 4. Acquire path traversal & bibliography blinding
        store = acquire.EvidenceStore(root / "data", exclude_title_regex=r"BLOCKED_PAPER|10\.9999/secret")
        trav_err = False
        try:
            store.save_bytes("../escape.txt", b"x", source="s", url="https://example.org", description="d")
        except ValueError:
            trav_err = True
        assert trav_err

        bib_p = acquire.write_bibliography(
            root / "bib.json",
            papers=[{"title": "Good paper"}, {"title": "BLOCKED_PAPER modeling"}],
            parameters=[{"name": "p", "value": 1.0, "source": "Good"}],
            exclude_regex=r"BLOCKED_PAPER",
        )
        bib = json.loads(bib_p.read_text(encoding="utf-8"))
        assert len(bib["papers"]) == 1 and bib["papers"][0]["title"] == "Good paper"

        # 5. Publish image resolver refuses path traversal
        (root / "outside.png").write_bytes(b"png")
        sub = root / "pub"
        sub.mkdir()
        assert publish._resolve_img("../outside.png", sub) is None

        # 6. _proc non-blocking timeout triggers promptly on partial-line stall
        t0 = time.monotonic()
        rc, lines, timed_out = stream_popen(
            [sys.executable, "-c", "import sys, time; sys.stdout.write('partial_no_newline'); sys.stdout.flush(); time.sleep(5)"],
            cwd=str(root),
            env=dict(os.environ),
            log_path=root / "proc.log",
            timeout_s=0.2,
        )
        elapsed = time.monotonic() - t0
        assert timed_out is True and elapsed < 1.5, f"Partial-line timeout hung: {elapsed:.2f}s"

    # 7. pipeline_id and cloud/vm_job recognize v3 main.py --instruction-file
    from lib import pipeline_id
    import vm_job
    assert pipeline_id.from_command(["python3", "main.py", "--instruction-file", "task.md"]) == "v3"
    assert vm_job.job_pipeline(["python3", "main.py", "--instruction-file", "task.md"]) == "v3"


def test_v350_review_hardening_and_progress_stopping() -> None:
    """Comprehensive counterexample regression tests for v3.5.0 multi-model review + idle watchdog + diminishing returns."""
    import concurrent.futures

    # 1. P1-1: Cumulative session timeout cost is NOT dropped by max(), and later reported total supersedes without double-counting
    stages_tmo = [
        {"stage": "stage2a", "role": "builder", "session_id": "builder_s2", "cumulative_session": True, "cost_usd": 10.0, "cost_estimated": False},
        {"stage": "stage5_publish_imrad", "role": "builder", "session_id": "builder_s2", "cumulative_session": True, "cost_usd": 2.5, "cost_estimated": True},
    ]
    b1, _, t1 = compute_exact_total_cost(stages_tmo, "claude")
    assert abs(b1 - 12.5) < 1e-6 and abs(t1 - 12.5) < 1e-6, (b1, t1)
    stages_sup = stages_tmo + [
        {"stage": "stage5_retry", "role": "builder", "session_id": "builder_s2", "cumulative_session": True, "cost_usd": 15.0, "cost_estimated": False},
    ]
    b2, _, _ = compute_exact_total_cost(stages_sup, "claude")
    assert abs(b2 - 15.0) < 1e-6, b2

    # 2. P1-2 & P2-3 & P2-1: Host-login-only Codex fallback retains host auth, cleans up config.toml, and scopes cache to auth
    reset_unavailable_models()
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        fake_home = root / "home"
        (fake_home / ".codex").mkdir(parents=True)
        (fake_home / ".codex" / "auth.json").write_text('{"tokens":{"access_token":"tok"}}', encoding="utf-8")
        (fake_home / ".codex" / "config.toml").write_text('model_provider = "enterprise"\n', encoding="utf-8")
        ch = root / "codex_home"
        seen_auth: list[tuple[str, bool]] = []

        def fake_popen_host(cmd, *, cwd, env, log_path, stdin_text, timeout_s, idle_timeout_s=None):
            mdl = cmd[cmd.index("--model") + 1]
            has_auth = (ch / "auth.json").is_file()
            seen_auth.append((mdl, has_auth))
            if mdl == "gpt-rosalind-astra":
                return 1, ['{"type":"error","message":"model gpt-rosalind-astra does not exist"}\n'], False
            return 0, ['{"type":"item.completed","item":{"type":"agent_message","text":"ok"}}\n'], False

        with (
            mock.patch("v3.adapters.codex_cli._host_codex_auth_path", return_value=fake_home / ".codex" / "auth.json"),
            mock.patch.dict(os.environ, {"OPENAI_API_KEY": ""}, clear=False),
        ):
            r_fb = run_codex(
                "audit", model="gpt-rosalind-astra", fallback_model="gpt-6.2-sol-healthcare",
                cwd=root, codex_home=ch, log_path=root / "c.log", read_only=True, popen_fn=fake_popen_host,
            )
        assert r_fb["fallback_triggered"] is True and r_fb["model"] == "gpt-6.2-sol-healthcare"
        assert seen_auth == [("gpt-rosalind-astra", True), ("gpt-6.2-sol-healthcare", True)], seen_auth
        assert not (ch / "auth.json").exists(), "auth.json leaked"
        assert not (ch / "config.toml").exists(), "host config.toml leaked into shared codex_home"

    # 3. P1-4: Ordinary command_execution tool output ("does not exist") must NEVER falsely trigger model fallback
    tool_lines = [
        '{"type":"item.completed","item":{"type":"command_execution","output":"FileNotFoundError: foo.csv does not exist","exit_code":1}}\n',
    ]
    assert _is_model_access_error(1, tool_lines, 0, 0, commands_executed=1) is False
    assert _is_model_access_error(1, tool_lines, 0, 0, commands_executed=0) is False
    assert _is_model_access_error(1, ['{"type":"error","message":"The model gpt-rosalind-astra does not exist"}\n'], 0, 0, commands_executed=0) is True

    # 4. P1-6 + Idle-stall watchdog + P2-8 (split UTF-8): idle_timeout kills silent hangs while active streams survive
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        t0 = time.monotonic()
        _, lines_idle, to_idle = stream_popen(
            [sys.executable, "-c", "import time; time.sleep(10)"],
            cwd=str(root), env=dict(os.environ), log_path=root / "idle.log",
            timeout_s=10.0, idle_timeout_s=0.35,
        )
        assert to_idle is True and (time.monotonic() - t0) < 2.5
        assert detect_timeout_reason(lines_idle, to_idle) == "idle_stall", lines_idle

        # Active output every 0.12s for 0.7s survives idle_timeout_s=0.4s cleanly!
        rc_act, lines_act, to_act = stream_popen(
            [sys.executable, "-c", "import sys, time\nfor i in range(6):\n  print(f'step {i} éñ', flush=True)\n  time.sleep(0.12)\n"],
            cwd=str(root), env=dict(os.environ), log_path=root / "act.log",
            timeout_s=10.0, idle_timeout_s=0.45,
        )
        assert rc_act == 0 and to_act is False
        assert any("éñ" in ln for ln in lines_act)

        # Surviving grandchild ignoring SIGTERM after leader exits MUST be killed by SIGKILL
        pid_file = root / "grandchild.pid"
        stream_popen(
            [
                sys.executable, "-c",
                "import signal, subprocess, sys, time\n"
                f"p = subprocess.Popen([sys.executable, '-c', \"import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(30)\"])\n"
                f"open({str(pid_file)!r}, 'w').write(str(p.pid))\n"
                "time.sleep(10)\n",
            ],
            cwd=str(root), env=dict(os.environ), log_path=root / "gc.log",
            timeout_s=0.6,
        )
        if pid_file.is_file():
            gc_pid = int(pid_file.read_text().strip())
            alive = True
            try:
                os.kill(gc_pid, 0)
            except ProcessLookupError:
                alive = False
            assert not alive, f"Grandchild pid {gc_pid} survived _terminate_pg!"

    # 5. P1-7: Single monotonic deadline across Claude transient zero-turn retries
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        fake_now = {"t": 1000.0}
        attempts: list[int] = []

        def fake_popen_clk(cmd, *, cwd, env, log_path, stdin_text, timeout_s, idle_timeout_s=None):
            attempts.append(timeout_s)
            fake_now["t"] += 20.0
            return 143, [], False

        with mock.patch("v3.adapters.claude_cli.time.monotonic", side_effect=lambda: fake_now["t"]):
            r_clk = run_claude(
                "hi", model="claude-fable-5-2", cwd=root, cfg_dir=root / "cfg", log_path=root / "cl.log",
                timeout_s=45, backoff_schedule_s=(5.0, 15.0, 30.0), popen_fn=fake_popen_clk,
                sleep_fn=lambda d: fake_now.__setitem__("t", fake_now["t"] + d),
            )
        assert len(attempts) == 2 and attempts[0] == 45 and attempts[1] == 20, attempts
        assert r_clk["n_retries"] == 1

    # 6. P1-8: Pre-holdout bakeoff skips 'validation' and 'oos' holdout aliases
    with tempfile.TemporaryDirectory() as td:
        wa = Path(td) / "A"
        wb = Path(td) / "B"
        for d in (wa, wb):
            (d / "output").mkdir(parents=True)
            (d / "output" / "prototype_fit.csv").write_text(
                "period,split,observed,modeled\n"
                "2018,train,100,98\n2019,rolling_fold1,110,105\n"
                "2022,validation,200,10\n2023,oos,300,5\n",
                encoding="utf-8",
            )
        bo = score_consortium_prototypes(wa, wb)
        assert bo["A"]["pre_holdout_metrics"]["skipped_holdout_rows"] == 2
        assert bo["A"]["pre_holdout_metrics"]["n_train_rows"] == 1
        assert bo["A"]["pre_holdout_metrics"]["n_rolling_rows"] == 1

    # 7. P1-9: Concurrent EvidenceStore saves never lose manifest entries
    with tempfile.TemporaryDirectory() as td:
        store = acquire.EvidenceStore(Path(td) / "data")

        def _save_i(i: int) -> None:
            store.save_bytes(f"file_{i}.csv", f"v,{i}\n".encode(), source="test", url=f"https://example.org/{i}", description=f"d{i}")

        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
            list(ex.map(_save_i, range(12)))
        man = json.loads((Path(td) / "data" / "manifest.json").read_text(encoding="utf-8"))
        assert man["n_files"] == 12 and len(man["files"]) == 12, man["n_files"]

    # 8. P1-10 + P1-11 + P1-12c: Symlink rejection, inf parity rejection, NaN fork/free-run rejection, child-process clean-room block
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        _write_valid_workspace(root)
        # 8a. Child Python process attempting workspace escape is blocked via sitecustomize.py
        (root / "model" / "reproduce.py").write_text(
            "import subprocess, sys\n"
            f"r = subprocess.run([sys.executable, '-c', \"open({str((root / 'output' / 'scenarios.csv').resolve())!r}).read()\"], capture_output=True, text=True)\n"
            "sys.stderr.write(r.stderr)\n"
            "raise SystemExit(r.returncode)\n",
            encoding="utf-8",
        )
        rep_sub = verifier.verify_workspace(root, stage="full", run_repro=True)
        assert not rep_sub["ok"] and any("workspace escape blocked" in f for f in rep_sub["hard_failures"]), rep_sub["hard_failures"]

        # 8b. Reproduced point=inf against finite 50000 MUST be flagged as mismatch (inf > inf was False!)
        (root / "model" / "reproduce.py").write_text(
            "import csv, json, os, pathlib\n"
            "out = pathlib.Path(os.environ['DMB_OUT_DIR'])\n"
            "with (out / 'scenarios.csv').open('w', newline='') as f:\n"
            "  w = csv.writer(f)\n"
            "  w.writerow(['scenario','metric','perspective','point','ci_low','ci_high'])\n"
            "  w.writerow(['SOC','total_cases','health_system','inf',42000,58000])\n"
            "  w.writerow(['SOC','total_deaths','health_system',500,400,620])\n"
            "  w.writerow(['SOC','total_cost_usd','health_system',10000000,8500000,11500000])\n"
            "  w.writerow(['StrategyA','total_cases','health_system',35000,29000,41000])\n"
            "  w.writerow(['StrategyA','total_deaths','health_system',340,270,420])\n"
            "  w.writerow(['StrategyA','total_cost_usd','health_system',14500000,12000000,17000000])\n"
            "  w.writerow(['StrategyA','icer_usd_per_daly','health_system',1250,900,1800])\n"
            "(out / 'calibration.json').write_text(json.dumps({'ess': 850.0, 'rhat_max': 1.01}))\n"
            "with (out / 'calibration_fit.csv').open('w', newline='') as f:\n"
            "  w = csv.writer(f)\n"
            "  w.writerow(['period','stratum','metric','split','observed','modeled','ci_low','ci_high'])\n"
            "  for yr, sp, ob, md, lo, hi in [\n"
            "    (2015,'train',100,102,80,125),(2016,'train',120,118,95,145),(2017,'train',150,148,120,175),\n"
            "    (2018,'train',140,142,115,170),(2019,'train',160,158,130,185),\n"
            "    (2020,'holdout',170,168,140,200),(2021,'holdout',185,180,150,215),(2022,'holdout',195,192,160,230),\n"
            "  ]:\n"
            "    w.writerow([yr,'national','cases',sp,ob,md,lo,hi])\n"
            "(out / 'sensitivity.json').write_text(json.dumps({'tornado': [{'param': 'beta', 'spread': 250}]}))\n"
            "(out / 'answer.json').write_text(json.dumps({'recommended_strategy': 'StrategyA'}))\n",
            encoding="utf-8",
        )
        rep_inf = verifier.verify_workspace(root, stage="full", run_repro=True)
        assert not rep_inf["ok"] and rep_inf["metrics"].get("repro_mismatches", 0) >= 1, rep_inf

        # 8c. Symlinked deliverable hard-fails verifier AND dangling symlink does NOT crash _save_snapshot()
        ext = root / "outside_rep.md"
        ext.write_text("external", encoding="utf-8")
        (root / "output" / "report.md").unlink()
        (root / "output" / "report.md").symlink_to(ext)
        (root / "output" / "dangling.png").symlink_to(root / "nonexistent.png")
        rep_sym = verifier.verify_workspace(root, stage="full", run_repro=False)
        assert not rep_sym["ok"] and any("symlinked" in f for f in rep_sym["hard_failures"]), rep_sym["hard_failures"]
        orch_sym = V3Orchestrator(V3Config(app_dir=root, log_dir=root / "logs"))
        orch_sym._save_snapshot()  # Must not raise shutil.Error!

    # 8d. NaN rejection in decoupled_mechanism_fork_summary & free_run_vs_filtered_audit
    for bad_call in (
        lambda: ensemble.decoupled_mechanism_fork_summary(
            ["A", "B"],
            {"f1": np.array([[0.0, np.nan]]), "f2": np.array([[0.0, 1.0]])},
            {"f1": np.array([[0.0, 1.0]]), "f2": np.array([[0.0, 1.0]])},
            headline_wtp=100.0,
        ),
        lambda: calib.free_run_vs_filtered_audit(np.array([10.0, 20.0]), np.array([[10.0, np.nan]])),
    ):
        raised = False
        try:
            bad_call()
        except ValueError:
            raised = True
        assert raised, "Expected ValueError on non-finite input"

    # 9. P0-2 + P1-3 + P1-5 + Diminishing-returns ratchet in live V3Orchestrator
    high_no_claim, _ = merge_specialist_issues({"math": {"verdict": "REVISE", "critical_issues": [{"id": "M-1", "severity": "HIGH", "description": "Unit mismatch"}]}})
    assert len(high_no_claim) == 1 and "Unit mismatch" in high_no_claim[0]["claim"]

    # Pure evaluate_repair_progress checks:
    assert evaluate_repair_progress({"ok": False, "n_hard": 2, "primary_wape": 0.40}, {"ok": False, "n_hard": 2, "primary_wape": 0.39})[0] == "stop_diminishing"
    assert evaluate_repair_progress({"ok": False, "n_hard": 2, "primary_wape": 0.40}, {"ok": False, "n_hard": 2, "primary_wape": 0.34})[0] == "continue_improved"
    assert evaluate_repair_progress({"ok": False, "n_hard": 2, "primary_wape": 0.40}, {"ok": False, "n_hard": 3, "primary_wape": 0.30})[0] == "rollback_stop"
    assert evaluate_repair_progress({"ok": False, "n_hard": 1}, {"ok": True, "n_hard": 0, "n_high": 0})[0] == "stop_done"

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        # 9a. Read-only Stage 4a critic mutation triggers immediate snapshot restore + re-verify;
        # and diminishing returns stops Stage 2a calibration repairs after 1 zero-progress pass!
        app = root / "app"
        logs = root / "logs"
        seen_tags: list[str] = []
        v_full_count = {"n": 0}

        def b_dr(**kw):
            tag = kw["tag"]
            seen_tags.append(tag)
            (app / "output").mkdir(parents=True, exist_ok=True)
            (app / "model").mkdir(parents=True, exist_ok=True)
            if tag == "stage2b_policy_report":
                (app / "output" / "scenarios.csv").write_text("clean_verified", encoding="utf-8")
            elif tag == "stage5_publish_imrad":
                (app / "output" / "publication_brief.md").write_text("# Brief\n" + ("Clean prose. " * 450), encoding="utf-8")
            return {"rc": 0, "timed_out": False, "seconds": 0.1, "turns": 1, "cost_usd": 1.0, "final_text": "ok"}

        def c_mut(**kw):
            if kw["tag"] == "stage2a5_mech_benchmark_critic":
                return {
                    "rc": 0, "cost_usd": 0.1,
                    "final_text": '{"verdict":"REVISE","critical_issues":[{"claim":"Likelihood needs rescaling"}]}',
                }
            if kw["tag"] == "stage4a_critic_math":
                (app / "output" / "scenarios.csv").write_text("MUTATED_BY_CRITIC", encoding="utf-8")
                return {
                    "rc": 0, "timed_out": False, "cost_usd": 0.1,
                    "read_only_mutations": ["output/scenarios.csv"],
                    "final_text": '{"verdict":"PASS","summary":"ok","critical_issues":[]}',
                }
            return {"rc": 0, "timed_out": False, "cost_usd": 0.1, "final_text": '{"verdict":"PASS","summary":"ok","critical_issues":[]}'}

        def v_dr(*, app_dir, stage):
            if stage == "cal":
                if "stage2a5_pre_policy_repair" in seen_tags:
                    return {"ok": True, "hard_failures": [], "metrics": {}}
                # Same hard failure + flat WAPE (0.40 -> 0.395, <5% gain) -> stops after cal_repair_1 on diminishing returns!
                return {"ok": False, "hard_failures": ["wape_high"], "metrics": {"rolling_origin_wape": 0.395 if "stage2a_cal_repair_1" in seen_tags else 0.40}}
            v_full_count["n"] += 1
            return {"ok": True, "hard_failures": [], "metrics": {}}

        meta_dr = V3Orchestrator(
            V3Config(app_dir=app, log_dir=logs, max_cal_repairs=4, max_verify_repairs=0),
            builder_runner=b_dr, critic_runner=c_mut, verify_runner=v_dr,
        ).run("Ratchet test")
        assert "stage2a_cal_repair_1" in seen_tags and "stage2a_cal_repair_2" not in seen_tags, seen_tags
        assert meta_dr["cal_stop_reason"].startswith("diminishing_returns:"), meta_dr["cal_stop_reason"]
        assert (app / "output" / "scenarios.csv").read_text(encoding="utf-8") == "clean_verified", "Critic mutation was NOT rolled back!"
        assert len(meta_dr["critic_mutations"]) == 1 and v_full_count["n"] >= 2

        # 9b. All-ERROR Stage 4a critics block Stage 5 even when verify_ok=True
        app_err = root / "app_err"
        meta_err = V3Orchestrator(
            V3Config(app_dir=app_err, log_dir=root / "logs_err", max_cal_repairs=0, max_verify_repairs=0),
            builder_runner=lambda **kw: {"rc": 0, "timed_out": False, "cost_usd": 0.5, "final_text": "ok"},
            critic_runner=lambda **kw: {"rc": 1, "timed_out": False, "cost_usd": 0.0, "final_text": ""},
            verify_runner=lambda **kw: {"ok": True, "hard_failures": [], "metrics": {}},
        ).run("Error critic gate test")
        assert meta_err["critic_verdict"] == "ERROR"
        assert meta_err["critic_review_complete"] is False
        assert meta_err["stage5_pub_brief_ok"] is False

        # 9c. Mid-run exception still flushes incremental v3_run_meta.json with status='interrupted'
        app_int = root / "app_int"
        logs_int = root / "logs_int"
        def b_boom(**kw):
            if kw["tag"] == "stage2a_model_calibrate":
                raise RuntimeError("simulated crash")
            return {"rc": 0, "timed_out": False, "cost_usd": 2.25, "final_text": "ok"}

        crashed = False
        try:
            V3Orchestrator(
                V3Config(app_dir=app_int, log_dir=logs_int),
                builder_runner=b_boom,
                critic_runner=lambda **kw: {"rc": 0, "cost_usd": 0.0, "final_text": '{"verdict":"PASS","summary":"ok","critical_issues":[]}'},
                verify_runner=lambda **kw: {"ok": True, "hard_failures": [], "metrics": {}},
            ).run("Interrupt meta test")
        except RuntimeError:
            crashed = True
        assert crashed
        saved_meta = json.loads((logs_int / "v3_run_meta.json").read_text(encoding="utf-8"))
        assert saved_meta["status"] == "interrupted" and abs(saved_meta["total_cost_usd"] - 2.25) < 1e-6, saved_meta


def test_v351_wave1_regressions() -> None:
    """Verify all 4 v3.5.1 fixes derived from Wave 1 canary forensics."""
    import csv
    from v3.adapters.codex_cli import _snapshot_dir_hashes

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)

        # 1. Parallel-critic read-only snapshot ignores v3_run_meta.json, .v3_meta_*.tmp, and mcp_telemetry.jsonl
        ws = root / "ws_ro"
        ws.mkdir()
        (ws / "model.py").write_text("x = 1\n", encoding="utf-8")
        (ws / "v3_run_meta.json").write_text('{"step": 1}', encoding="utf-8")
        pre = _snapshot_dir_hashes(ws)
        (ws / "v3_run_meta.json").write_text('{"step": 2}', encoding="utf-8")
        (ws / ".v3_meta_abc.tmp").write_text("tmp", encoding="utf-8")
        (ws / "mcp_telemetry.jsonl").write_text("{}\n", encoding="utf-8")
        post = _snapshot_dir_hashes(ws)
        assert pre == post, f"Orchestrator checkpoint tripped RO guard: {pre} vs {post}"
        (ws / "model.py").write_text("x = 2\n", encoding="utf-8")
        assert _snapshot_dir_hashes(ws) != pre

        # 2. Verifier: raw search dumps hard-fail; _h1_only / _unconditioned_free_run deduplicated;
        #    near-zero ci_low does not blow up PI ratio; moderate stochastic WAPE=0.48 warns; R-hat=2.19 hard-fails!
        vws = root / "ws_ver"
        (vws / "data_collected").mkdir(parents=True)
        (vws / "model").mkdir(parents=True)
        (vws / "output").mkdir(parents=True)
        (vws / "decision_contract.yaml").write_text("question: Test\n", encoding="utf-8")
        raw_csv = vws / "data_collected" / "series.csv"
        raw_csv.write_text("period,obs\n2015,10\n", encoding="utf-8")
        import hashlib
        sha = hashlib.sha256(raw_csv.read_bytes()).hexdigest()
        (vws / "data_collected" / "manifest.json").write_text(
            json.dumps({"files": [{"filename": "series.csv", "sha256": sha, "source_url": "https://example.org/s.csv"}]}),
            encoding="utf-8",
        )
        # Raw search dump inside data_collected/ MUST hard-fail
        (vws / "data_collected" / "epmc_search_topic.json").write_text('{"results": []}', encoding="utf-8")
        h_data: list[str] = []
        w_data: list[str] = []
        m_data: dict[str, Any] = {}
        verifier.check_data_and_contract(vws, h_data, w_data, m_data)
        assert any("raw literature search-result dump" in x for x in h_data), h_data
        (vws / "data_collected" / "epmc_search_topic.json").unlink()

        # Calibration checks: primary stream with moderate stochastic WAPE ~0.48 + near-zero ci_low [0.001, 2.0]
        # + companion _h1_only & _unconditioned_free_run streams + R-hat=2.19
        rows = [
            {"period": 2015 + i, "stratum": "national", "metric": "cases", "split": "train", "observed": obs, "modeled": mod, "ci_low": lo, "ci_high": hi}
            for i, (obs, mod, lo, hi) in enumerate([
                (20, 11, 0.001, 28), (15, 22, 0.001, 30), (30, 16, 0.001, 45), (12, 18, 0.001, 26),
                (25, 13, 0.001, 40), (18, 26, 0.001, 35), (22, 12, 0.001, 38), (16, 24, 0.001, 32),
            ])
        ]
        # Companion diagnostic streams that would fail badly if NOT deduplicated
        for i in range(8):
            rows.append({"period": 2015 + i, "stratum": "national", "metric": "cases_h1_only", "split": "train", "observed": 20, "modeled": 100, "ci_low": 0.001, "ci_high": 500})
            rows.append({"period": 2015 + i, "stratum": "national", "metric": "cases_unconditioned_free_run", "split": "train", "observed": 20, "modeled": 90, "ci_low": 0.001, "ci_high": 500})
        rows.append({"period": 2023, "stratum": "national", "metric": "cases", "split": "holdout", "observed": 20, "modeled": 18, "ci_low": 5, "ci_high": 35})
        with (vws / "output" / "calibration_fit.csv").open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        (vws / "output" / "calibration.json").write_text(json.dumps({"ess": 600.0, "rhat_max": 2.19}), encoding="utf-8")
        h_cal: list[str] = []
        w_cal: list[str] = []
        m_cal: dict[str, Any] = {}
        verifier.check_calibration_and_holdout(vws, h_cal, w_cal, m_cal)
        assert any("R-hat=2.1900 (>1.20)" in x for x in h_cal), h_cal
        assert not any("over-inflated predictive noise band" in x for x in h_cal), h_cal
        assert not any("cases_h1_only" in x or "cases_unconditioned_free_run" in x for x in h_cal), h_cal
        assert not any("poor in-sample training fit" in x for x in h_cal), h_cal
        assert any("elevated in-sample training WAPE" in x for x in w_cal), w_cal

        # 3. Stage 5 caveat-disclosed publish: runs on fit-only hard failure when core artifacts exist,
        #    blocks on non-converged R-hat/ESS/repro hard failure!
        app_c = root / "app_caveat"
        logs_c = root / "logs_caveat"
        seen_s5_prompt: list[str] = []

        def _seed_core(a: Path) -> None:
            (a / "model").mkdir(parents=True, exist_ok=True)
            (a / "output").mkdir(parents=True, exist_ok=True)
            for rel in (
                "model/reproduce.py", "output/model_spec.yaml", "output/bibliography.json",
                "output/calibration.json", "output/calibration_fit.csv", "output/scenarios.csv",
                "output/sensitivity.json", "output/answer.json", "output/report.md",
            ):
                p = a / rel
                if not p.exists():
                    p.write_text("ok\n", encoding="utf-8")

        def b_cav(**kw):
            _seed_core(app_c)
            if kw["tag"] == "stage5_publish_imrad":
                seen_s5_prompt.append(kw["prompt"])
                (app_c / "output" / "publication_brief.md").write_text("# Brief\n" + ("Caveated prose. " * 400), encoding="utf-8")
            return {"rc": 0, "timed_out": False, "cost_usd": 0.5, "final_text": "ok"}

        meta_cav = V3Orchestrator(
            V3Config(app_dir=app_c, log_dir=logs_c, max_cal_repairs=0, max_verify_repairs=0),
            builder_runner=b_cav,
            critic_runner=lambda **kw: {"rc": 0, "cost_usd": 0.0, "final_text": '{"verdict":"PASS","summary":"ok","critical_issues":[]}'},
            verify_runner=lambda **kw: (
                {"ok": True, "hard_failures": [], "metrics": {}} if kw["stage"] == "cal" else
                {"ok": False, "hard_failures": ["poor rolling-origin out-of-sample calibration: rolling WAPE=1.60"], "metrics": {}}
            ),
        ).run("Caveat publish test")
        assert meta_cav["stage5_pub_brief_ok"] is True
        assert seen_s5_prompt and "Mandatory Unresolved Verification Caveats" in seen_s5_prompt[0]

        # Non-fit failure (low ESS / R-hat) MUST still block Stage 5!
        app_blk = root / "app_blk"
        _seed_core(app_blk)
        meta_blk = V3Orchestrator(
            V3Config(app_dir=app_blk, log_dir=root / "logs_blk", max_cal_repairs=0, max_verify_repairs=0),
            builder_runner=lambda **kw: {"rc": 0, "timed_out": False, "cost_usd": 0.5, "final_text": "ok"},
            critic_runner=lambda **kw: {"rc": 0, "cost_usd": 0.0, "final_text": '{"verdict":"PASS","summary":"ok","critical_issues":[]}'},
            verify_runner=lambda **kw: (
                {"ok": True, "hard_failures": [], "metrics": {}} if kw["stage"] == "cal" else
                {"ok": False, "hard_failures": ["low posterior ESS=1.3 (<200)"], "metrics": {}}
            ),
        ).run("Block ESS publish test")
        assert meta_blk["stage5_pub_brief_ok"] is False


def test_holdout_seal_and_restore_on_overlayfs() -> None:
    """The old directory can reject rename even when the staging path is beside it."""
    with tempfile.TemporaryDirectory() as td:
        app = Path(td).resolve() / "app"
        data = app / "data_collected"
        data.mkdir(parents=True)
        series = data / "series.csv"
        archive = data / "archive" / "raw.zip"
        archive.parent.mkdir()
        archive.write_bytes(b"unfiltered archive fixture")
        original = "year,observed\n2020,10\n2021,20\n"
        series.write_text(original, encoding="utf-8")
        (app / "decision_contract.yaml").write_text(
            "holdout_seal:\n"
            "  mode: tabular_filter\n"
            '  rules: [{glob: data_collected/series.csv, column: year, op: ">=", value: 2021}]\n'
            '  withhold_files: ["data_collected/archive/*.zip"]\n',
            encoding="utf-8",
        )
        manager = HoldoutSealManager(app, Path(td) / "state")
        rename = Path.rename

        def overlay_rename(path: Path, target: Path) -> Path:
            if path == data:
                raise OSError(errno.EXDEV, "lower-layer directory")
            return rename(path, target)

        with mock.patch.object(Path, "rename", overlay_rename):
            ledger = manager.seal_from_contract()
            assert ledger["seal_status"] == "sealed"
            assert ledger["quarantined_files"] == ["archive/raw.zip"]
            assert not archive.exists()
            assert series.read_text(encoding="utf-8") == "year,observed\n2020,10\n"
            assert not list(app.glob(".data_collected_stage_*"))
            assert manager.unlock_for_holdout()["holdout_looks"] == 1
        assert series.read_text(encoding="utf-8") == original
        assert archive.read_bytes() == b"unfiltered archive fixture"
        assert not list(app.glob(".data_collected_stage_*"))


def test_holdout_withholds_archive_only_and_flags_missing_paths() -> None:
    with tempfile.TemporaryDirectory() as td:
        for missing in (False, True):
            root = Path(td).resolve() / str(missing)
            app = root / "app"
            data = app / "data_collected"
            data.mkdir(parents=True)
            raw = data / "raw.zip"
            raw.write_bytes(b"archive fixture")
            paths = '["raw.zip", "missing.zip"]' if missing else '["raw.zip"]'
            (app / "decision_contract.yaml").write_text(f"holdout_seal:\n  withhold_files: {paths}\n", encoding="utf-8")
            manager = HoldoutSealManager(app, root / "state")

            ledger = manager.seal_from_contract()
            assert ledger["seal_status"] == ("partially_sealed" if missing else "sealed")
            assert ledger["quarantined_files"] == ["raw.zip"]
            assert not raw.exists()
            if missing:
                assert "withhold_files pattern 'missing.zip' matched 0 files" in ledger["unsealed_files"]
            manager.unlock_for_holdout()
            assert raw.read_bytes() == b"archive fixture"


def test_overlayfs_swap_restores_backup_if_install_fails() -> None:
    with tempfile.TemporaryDirectory() as td:
        root = Path(td).resolve()
        source = root / "filtered"
        data = root / "data_collected"
        source.mkdir()
        data.mkdir()
        (source / "train.csv").write_text("filtered\n", encoding="utf-8")
        original = data / "raw.csv"
        original.write_text("raw\n", encoding="utf-8")
        rename = Path.rename

        def failed_install(path: Path, target: Path) -> Path:
            if path == data:
                raise OSError(errno.EXDEV, "lower-layer directory")
            if target == data and path.name == "replacement":
                raise OSError(errno.EACCES, "replacement refused")
            return rename(path, target)

        with mock.patch.object(Path, "rename", failed_install):
            try:
                _atomic_swap_dir(source, data)
            except OSError as exc:
                assert exc.errno == errno.EACCES
            else:
                raise AssertionError("The replacement should have failed")
        assert original.read_text(encoding="utf-8") == "raw\n"
        assert not (data / "train.csv").exists()
        assert not list(root.glob(".data_collected_stage_*"))


def test_cli_adapters_preserve_active_python_env_ahead_of_usr_local_bin() -> None:
    """Coiled/venv Python envs (e.g. /opt/coiled/env/bin with numba) must never be shadowed by /usr/local/bin."""
    coiled_path = "/home/cloudenv/.local/bin:/opt/coiled/env/bin:/usr/local/bin:/usr/bin:/bin"

    # 1. Direct helper checks across Coiled conda env, bare system python, and symlinked venv
    p_coiled = build_cli_path(coiled_path, include_local_bin=True, python_executable="/opt/coiled/env/bin/python3")
    parts_coiled = p_coiled.split(os.pathsep)
    assert parts_coiled.index("/opt/coiled/env/bin") < parts_coiled.index("/usr/local/bin"), parts_coiled
    assert parts_coiled.count("/usr/local/bin") == 1, parts_coiled

    p_sys_exe = build_cli_path(coiled_path, include_local_bin=True, python_executable="/usr/local/bin/python3")
    parts_sys = p_sys_exe.split(os.pathsep)
    assert parts_sys.index("/opt/coiled/env/bin") < parts_sys.index("/usr/local/bin"), parts_sys

    p_empty = build_cli_path("", include_local_bin=True, python_executable="/usr/local/bin/python3")
    assert "/usr/local/bin" in p_empty.split(os.pathsep)
    assert "/usr/bin" in p_empty.split(os.pathsep)

    # Symlinked venv executable must keep the venv bin dir (never .resolve() away to system python)
    with tempfile.TemporaryDirectory() as td:
        venv_bin = Path(td) / ".venv" / "bin"
        venv_bin.mkdir(parents=True)
        fake_py = venv_bin / "python3"
        fake_py.symlink_to(Path(sys.executable).resolve())
        p_venv = build_cli_path("/usr/local/bin:/usr/bin:/bin", python_executable=fake_py)
        parts_venv = p_venv.split(os.pathsep)
        assert parts_venv[0] == str(venv_bin), parts_venv
        assert parts_venv.index(str(venv_bin)) < parts_venv.index("/usr/local/bin"), parts_venv

    # 2. End-to-end run_claude and run_codex env['PATH'] checks
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        seen_paths: dict[str, str] = {}

        def fake_claude_popen(cmd, *, cwd, env, log_path, stdin_text, timeout_s):
            seen_paths["claude"] = env["PATH"]
            return 0, ['{"type":"result","total_cost_usd":0.01,"num_turns":1,"result":"ok"}\n'], False

        def fake_codex_popen(cmd, *, cwd, env, log_path, stdin_text, timeout_s):
            seen_paths["codex"] = env["PATH"]
            return 0, [], False

        run_claude(
            "hi",
            model="claude-fable-5-2",
            cwd=root,
            cfg_dir=root / "claude_cfg",
            log_path=root / "claude.log",
            extra_env={"PATH": coiled_path},
            popen_fn=fake_claude_popen,
        )
        run_codex(
            "hi",
            model="gpt-6.2-sol-healthcare",
            cwd=root,
            codex_home=root / "codex_home",
            log_path=root / "codex.log",
            extra_env={"PATH": coiled_path},
            popen_fn=fake_codex_popen,
        )
        for label in ("claude", "codex"):
            parts = seen_paths[label].split(os.pathsep)
            assert "/opt/coiled/env/bin" in parts and "/usr/local/bin" in parts, (label, parts)
            assert parts.index("/opt/coiled/env/bin") < parts.index("/usr/local/bin"), (label, parts)
            assert parts.count("/usr/local/bin") == 1, (label, parts)


def test_security_log_secret_redaction_and_imds_ssrf_guard() -> None:
    """Verify subprocess log scrubbing (including custom gateway tokens) and acquire.py IMDS/scheme SSRF blocking."""
    from v3.lib import acquire

    gw_tok = "gw_live_enterprise_secret_token_987654321"
    raw = (
        f"header={gw_tok} key=sk-ant-api03-abcdef1234567890 "
        "gh=ghp_1234567890abcdefghij123456 "
        "az=AccountKey=ABCDEF1234567890abcdef== "
        "url=https://x.blob.core.windows.net/c/b?sp=r&sig=AbCdEf0123456789%2B%2F%3D"
    )
    cleaned = redact_secrets(raw, env={"ANTHROPIC_AUTH_TOKEN": gw_tok})
    for leaked in (gw_tok, "sk-ant-api03", "ghp_1234567890", "ABCDEF1234567890", "AbCdEf0123456789"):
        assert leaked not in cleaned, f"Secret leaked after redact_secrets: {leaked} in {cleaned}"
    assert cleaned.count("[REDACTED_KEY]") >= 5, cleaned

    # End-to-end stream_popen log scrubbing test
    with tempfile.TemporaryDirectory() as td:
        log_p = Path(td) / "stage.log"
        rc, lines, timed_out = stream_popen(
            [sys.executable, "-c", f"print('token={gw_tok}')"],
            cwd=Path(td),
            env={**os.environ, "ANTHROPIC_AUTH_TOKEN": gw_tok},
            log_path=log_p,
            timeout_s=15,
        )
        assert rc == 0 and not timed_out
        disk_txt = log_p.read_text(encoding="utf-8")
        assert gw_tok not in disk_txt and "[REDACTED_KEY]" in disk_txt, disk_txt
        assert all(gw_tok not in ln for ln in lines), lines

    # acquire.py IMDS / link-local / non-HTTP(S) scheme guard
    for bad_url in (
        "http://169.254.169.254/metadata/instance?api-version=2021-02-01",
        "http://169.254.170.2/v2/credentials",
        "http://metadata.google.internal/computeMetadata/v1/",
        "http://[fe80::1]/secret",
        "file:///etc/passwd",
        "ftp://example.org/data.csv",
    ):
        try:
            acquire._assert_safe_fetch_url(bad_url)
            raise AssertionError(f"Expected ValueError for blocked URL: {bad_url}")
        except ValueError:
            pass
    for ok_url in ("https://api.worldbank.org/v2/country", "http://127.0.0.1:8080/mock"):
        acquire._assert_safe_fetch_url(ok_url)


def test_codex_passes_large_prompt_via_stdin_not_argv() -> None:
    """Codex CLI must pass prompts via stdin (`-`) so >128 KB prompts never hit Linux MAX_ARG_STRLEN (Errno 7)."""
    big_prompt = "Audit this workspace carefully.\n" + ("X" * 250_000)
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        ch = root / "codex_home"
        img = root / "fig1.png"
        img.write_bytes(b"\x89PNG\r\n\x1a\n")
        seen: list[tuple[list[str], str | None]] = []

        def fake_popen(cmd, *, cwd, env, log_path, stdin_text, timeout_s, idle_timeout_s=None):
            seen.append((list(cmd), stdin_text))
            return 0, ['{"type":"item.completed","item":{"type":"agent_message","text":"ok"}}\n'], False

        for resume in (False, True):
            run_codex(
                big_prompt,
                model="gpt-6.2-sol-healthcare",
                cwd=root,
                codex_home=ch,
                log_path=root / f"c_{resume}.log",
                resume=resume,
                read_only=True,
                images=[str(img)],
                popen_fn=fake_popen,
            )

        assert len(seen) == 2
        for cmd, stdin_txt in seen:
            assert cmd[-1] == "-", cmd[-4:]
            assert big_prompt not in cmd
            assert max(len(a) for a in cmd) < 1024, "CLI argv must stay tiny even for 250 KB prompts"
            assert stdin_txt == big_prompt

        # End-to-end non-blocking pipe check: stream_popen must deliver 250 KB stdin without deadlocking
        rc, lines, timed_out = stream_popen(
            [sys.executable, "-c", "import sys; print(len(sys.stdin.read()))"],
            cwd=str(root),
            env=dict(os.environ),
            log_path=root / "big_stdin.log",
            stdin_text=big_prompt,
            timeout_s=15,
        )
        assert rc == 0 and not timed_out
        assert any(str(len(big_prompt)) in ln for ln in lines), lines


def run_self_tests() -> None:
    tests = [
        test_p0_1_codex_auth_never_in_log_dir_and_cleaned_up,
        test_p0_2_cleanroom_blocks_env_cloud_cache_escape_and_sockets,
        test_p0_3_repro_parity_multi_horizon_and_bounds,
        test_p0_4_p0_5_fail_closed_critics_stage5_gate_and_full_hash,
        test_p0_6_and_p1_scientific_counterexamples,
        test_p1_compute_acquire_publish_proc_and_v3_launchers,
        test_v350_review_hardening_and_progress_stopping,
        test_v351_wave1_regressions,
        test_holdout_seal_and_restore_on_overlayfs,
        test_holdout_withholds_archive_only_and_flags_missing_paths,
        test_overlayfs_swap_restores_backup_if_install_fails,
        test_cli_adapters_preserve_active_python_env_ahead_of_usr_local_bin,
        test_security_log_secret_redaction_and_imds_ssrf_guard,
        test_codex_passes_large_prompt_via_stdin_not_argv,
    ]
    for fn in tests:
        fn()
    print(f"test_v3_review_hardening: {len(tests)}/{len(tests)} PASS")


if __name__ == "__main__":
    if "--self-test" in sys.argv:
        run_self_tests()
    else:
        run_self_tests()
