#!/usr/bin/env python3
"""Self-tests for v3/lib/compute.py, cloud burst integration, and v3/harbor_agent.py."""
from __future__ import annotations

import io
import os
import re
import sys
import tarfile
import tempfile
from pathlib import Path
from unittest import mock

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from v3 import harbor_agent
from v3.lib import calib, compute
from v3.orchestrator import V3Config, V3Orchestrator


def test_parallel_map_local_and_dask_mock() -> None:
    """Verify local deterministic ordering and optional mock Dask burst dispatch."""
    res, info = compute.parallel_map(lambda x: x * x, [1, 2, 3, 4, 5], mode="local")
    assert res == [1, 4, 9, 16, 25]
    assert info["n_items"] == 5 and info["backend"].startswith("local_")

    class _FakeClient:
        def __init__(self) -> None:
            self.called = False

        def map(self, fn, items):
            self.called = True
            return [fn(x) for x in items]

        def gather(self, futs):
            return futs

    fc = _FakeClient()
    res2, info2 = compute.parallel_map(
        lambda x: x + 10, list(range(40)), mode="dask", dask_client=fc
    )
    assert fc.called is True
    assert info2["backend"] == "dask_client"
    assert res2 == [x + 10 for x in range(40)]


def test_burst_map_local_vs_coiled_auto_and_fail_closed() -> None:
    """Verify burst_map stays local when cheap/offline, bursts when heavy+configured, and fails closed."""
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        (root / "model").mkdir()
        (root / "model" / "worker.py").write_text(
            "def eval_item(d):\n    return int(d['x']) * 3 + 1\n",
            encoding="utf-8",
        )
        items = [{"x": i} for i in range(20)]

        # 1. Auto mode with no cluster stays strictly local ($0 cloud spend)
        res_loc, info_loc = compute.burst_map(
            "model/worker.py::eval_item",
            items,
            run_dir=root,
            mode="auto",
            environ={},
        )
        assert res_loc == [i * 3 + 1 for i in range(20)]
        assert info_loc["backend"].startswith("local_")
        assert info_loc["cloud_available"] is False

        # 2. Explicit coiled mode with no cluster fails closed
        failed_closed = False
        try:
            compute.burst_map("model/worker.py::eval_item", items, run_dir=root, mode="coiled", environ={})
        except RuntimeError as e:
            failed_closed = "no Coiled/Dask cluster" in str(e)
        assert failed_closed, "Expected fail-closed RuntimeError when mode='coiled' has no cluster"

        # 3. Auto mode with active scheduler and threshold met bursts to scripts.compute.map_fn
        calls = []

        class _FakeCompute:
            def map_fn(self, run_dir, fn_spec, inputs, **kwargs):
                calls.append((run_dir, fn_spec, len(inputs), kwargs))
                rows = [{"i": idx, "ok": True, "result": int(x["x"]) * 3 + 1} for idx, x in enumerate(inputs)]
                return rows, {"backend": "dask", "ok": len(rows), "failed": 0}

        env_cloud = {"MA_COMPUTE_SCHEDULER": "tcp://10.0.0.1:8786"}
        res_b, info_b = compute.burst_map(
            "model/worker.py::eval_item",
            items,
            run_dir=root,
            mode="auto",
            cpu_seconds_threshold=0.0,
            min_burst_items=4,
            environ=env_cloud,
            _compute_module=_FakeCompute(),
        )
        assert len(calls) == 1 and calls[0][2] == 19 and calls[0][3]["backend"] == "dask"
        assert info_b["backend"] == "coiled_dask"
        assert info_b["dask_summary"]["ok"] == 19
        assert res_b == [i * 3 + 1 for i in range(20)]

        # 4. Failed worker rows raise loudly instead of silently returning corrupted data
        class _FailingCompute:
            def map_fn(self, run_dir, fn_spec, inputs, **kwargs):
                return [{"i": 0, "ok": False, "error": "WorkerError: boom"}], {"backend": "dask", "failed": 1}

        raised_row_err = False
        try:
            compute.burst_map(
                "model/worker.py::eval_item",
                items[:5],
                run_dir=root,
                mode="coiled",
                environ=env_cloud,
                _compute_module=_FailingCompute(),
            )
        except RuntimeError as e:
            raised_row_err = "boom" in str(e)
        assert raised_row_err, "Expected RuntimeError when a burst worker row fails"


def test_amis_imis_chunked_burst_fanout() -> None:
    """Verify amis_imis fans out log-likelihood chunks via burst_map and recovers posterior accurately."""
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        (root / "model").mkdir()
        (root / "model" / "ll_worker.py").write_text(
            "import numpy as np\n"
            "def eval_ll(chunk):\n"
            "    th = np.asarray(chunk['theta'], dtype=float)\n"
            "    return (-0.5 * ((th - 0.65) / 0.08) ** 2).tolist()\n",
            encoding="utf-8",
        )
        burst_calls = []

        class _FakeCompute:
            def map_fn(self, run_dir, fn_spec, inputs, **kwargs):
                burst_calls.append(len(inputs))
                fn = compute._load_local_fn(Path(run_dir), fn_spec)
                rows = [{"i": idx, "ok": True, "result": fn(ch)} for idx, ch in enumerate(inputs)]
                return rows, {"backend": "dask", "ok": len(rows), "failed": 0}

        priors = [calib.PriorSpec("theta", "uniform", 0.0, 1.0)]
        with mock.patch.dict(os.environ, {"MA_COMPUTE_SCHEDULER": "tcp://10.0.0.1:8786"}, clear=False):
            out = calib.amis_imis(
                None,
                priors,
                n_init=400,
                n_steps=1,
                n_batch=200,
                n_post=200,
                ess_target=500.0,
                seed=11,
                loglik_fn_spec="model/ll_worker.py::eval_ll",
                run_dir=root,
                compute_mode="coiled",
                chunk_size=100,
                _compute_module=_FakeCompute(),
            )
        assert len(burst_calls) >= 1
        post_mean = float(np.mean(out["posterior_draws"]["theta"]))
        assert abs(post_mean - 0.65) < 0.05, f"Posterior mean drifted: {post_mean}"
        assert out["ess"] >= 80.0
        assert out["compute_telemetry"][0]["backend"] == "coiled_dask"


def test_scripts_compute_bundles_v3_workspace() -> None:
    """Verify scripts/compute.py bundles & fingerprints v3's model/, data_collected/, and repo v3/."""
    comp = compute._load_scripts_compute()
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        (root / "model").mkdir()
        (root / "data_collected").mkdir()
        (root / "model" / "sim.py").write_text("def eval_one(d):\n    return d['x']\n", encoding="utf-8")
        (root / "data_collected" / "obs.csv").write_text("year,val\n2020,10\n", encoding="utf-8")

        blob, bmeta = comp.make_bundle(str(root))
        assert bmeta["files"] >= 3
        with tarfile.open(fileobj=io.BytesIO(blob), mode="r:gz") as tf:
            names = tf.getnames()
        assert any(n.endswith("model/sim.py") for n in names), "v3 model/ missing from Dask bundle"
        assert any(n.endswith("data_collected/obs.csv") for n in names), "v3 data_collected/ missing from Dask bundle"
        assert any(n.endswith("v3/lib/compute.py") for n in names), "repo v3/ missing from Dask bundle"

        fp1 = comp.code_fingerprint(str(root), "model/sim.py::eval_one")
        (root / "data_collected" / "obs.csv").write_text("year,val\n2020,11\n", encoding="utf-8")
        fp2 = comp.code_fingerprint(str(root), "model/sim.py::eval_one")
        assert fp1 != fp2, "Changing data_collected/ did not invalidate code_fingerprint"


def test_orchestrator_cloud_burst_gating() -> None:
    """Verify V3Orchestrator injects CLOUD_BURST_ADDENDUM only when cluster active and fails closed."""
    with tempfile.TemporaryDirectory() as td:
        for has_cluster, comp_mode, expect_active in (
            (False, "auto", False),
            (True, "auto", True),
        ):
            app_dir = Path(td) / f"run_{has_cluster}"
            log_dir = Path(td) / f"logs_{has_cluster}"
            seen_prompts: dict[str, str] = {}

            def _builder(**kw):
                seen_prompts[kw["tag"]] = kw["prompt"]
                return {"rc": 0, "cost_usd": 0.0, "input_tokens": 0, "cached_tokens": 0, "output_tokens": 0, "final_text": "ok"}

            def _critic(**kw):
                return {"rc": 0, "cost_usd": 0.0, "input_tokens": 0, "cached_tokens": 0, "output_tokens": 0, "final_text": '{"verdict":"PASS","summary":"ok","critical_issues":[]}'}

            def _verify(**kw):
                return {"ok": True, "hard_failures": [], "metrics": {}}

            env_patch = {"MA_COMPUTE_SCHEDULER": "tcp://10.0.0.1:8786"} if has_cluster else {}
            with mock.patch.dict(os.environ, env_patch, clear=False):
                if not has_cluster:
                    os.environ.pop("MA_COMPUTE_SCHEDULER", None)
                    os.environ.pop("MA_COMPUTE_RESOURCE", None)
                cfg = V3Config(app_dir=app_dir, log_dir=log_dir, compute_mode=comp_mode, max_verify_repairs=0)
                meta = V3Orchestrator(cfg, builder_runner=_builder, critic_runner=_critic, verify_runner=_verify).run("Test commission")
            assert meta["compute"]["cloud_active"] is expect_active
            assert ("Cloud Compute Burst" in seen_prompts["stage2a_model_calibrate"]) is expect_active
            assert ("Cloud Compute Burst" in seen_prompts["stage2b_policy_report"]) is expect_active

        # Fail-closed check when compute_mode='coiled' without cluster
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("MA_COMPUTE_SCHEDULER", None)
            os.environ.pop("MA_COMPUTE_RESOURCE", None)
            cfg = V3Config(app_dir=Path(td) / "fail_closed", log_dir=Path(td) / "fail_logs", compute_mode="coiled")
            did_fail = False
            try:
                V3Orchestrator(cfg).run("Test commission")
            except RuntimeError as e:
                did_fail = "MA_COMPUTE_SCHEDULER" in str(e)
            assert did_fail, "V3Orchestrator must fail closed when compute_mode='coiled' has no cluster"


def test_harbor_package_discovery_and_dotenv_loader() -> None:
    files = harbor_agent.collect_v3_package_files()
    rels = {rel for _, rel in files}
    for req in (
        "v3/__init__.py",
        "v3/cli.py",
        "v3/orchestrator.py",
        "v3/consortium.py",
        "v3/snapshots.py",
        "v3/verifier.py",
        "v3/publish.py",
        "v3/lib/calib.py",
        "v3/lib/cea.py",
        "v3/lib/acquire.py",
        "v3/lib/plots.py",
        "v3/lib/compute.py",
        "v3/lib/ensemble.py",
        "v3/adapters/claude_cli.py",
        "v3/adapters/codex_cli.py",
        "v3/prompts/templates.py",
    ):
        assert req in rels, f"Missing {req} from collected v3 package files"

    with tempfile.TemporaryDirectory() as td:
        ep = Path(td) / ".env"
        ep.write_text('ANTHROPIC_API_KEY="sk-test-1"\nOPENAI_API_KEY=sk-test-2\nIGNORED=foo\n', encoding="utf-8")
        keys = harbor_agent.load_dotenv_keys((str(ep),))
        assert keys == {"ANTHROPIC_API_KEY": "sk-test-1", "OPENAI_API_KEY": "sk-test-2"}


def test_zero_domain_literals_in_harbor_and_compute() -> None:
    forbidden = re.compile(
        r"\b(dengue|malaria|measles|tuberculosis|gonorrhea|gonorrhoeae|lenacapavir|"
        r"nirsevimab|palivizumab|rsvpref|tak-?003|m72|nigeria|ethiopia|pakistan|brazil)\b",
        re.I,
    )
    for rel in ("v3/harbor_agent.py", "v3/lib/compute.py", "v3/prompts/templates.py"):
        txt = (REPO_ROOT / rel).read_text(encoding="utf-8")
        m = forbidden.search(txt)
        assert m is None, f"Forbidden domain literal {m.group(0)!r} found in {rel}"


def run_self_tests() -> None:
    tests = [
        test_parallel_map_local_and_dask_mock,
        test_burst_map_local_vs_coiled_auto_and_fail_closed,
        test_amis_imis_chunked_burst_fanout,
        test_scripts_compute_bundles_v3_workspace,
        test_orchestrator_cloud_burst_gating,
        test_harbor_package_discovery_and_dotenv_loader,
        test_zero_domain_literals_in_harbor_and_compute,
    ]
    for fn in tests:
        fn()
    print(f"test_v3_harbor_and_compute: {len(tests)}/{len(tests)} PASS")


if __name__ == "__main__":
    if "--self-test" in sys.argv:
        run_self_tests()
    else:
        run_self_tests()
