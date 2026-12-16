"""Tests for v4.4.7 live progress & debug-mode dashboard, multi-sweep discovery, and Coiled live CLI."""
from __future__ import annotations

import ast
import gzip
import json
import os
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from cloud import dmb_coiled_sweep
from v3 import calibration_dashboard as cd


def _make_workspace(
    root: Path,
    *,
    job_id: str = "study-001",
    vm_state: str = "running",
    sealed: bool = True,
    verify_ok: bool = False,
) -> tuple[Path, Path, Path]:
    job_dir = root / job_id
    app_dir = job_dir / "out" / "app"
    log_dir = job_dir / "out" / "v3_logs"
    (app_dir / "output").mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    (job_dir / "state.json").write_text(
        json.dumps({"job_id": job_id, "state": vm_state, "started": time.time() - 3600, "heartbeat": time.time()}),
        encoding="utf-8",
    )
    (log_dir / "v3_run_meta.json").write_text(
        json.dumps({
            "status": "running" if vm_state == "running" else "completed",
            "total_cost_usd": 42.5,
            "total_seconds": 3600.0,
            "seal_status": "sealed" if sealed else "unlocked",
            "holdout_looks": 0 if sealed else 1,
            "stages": [{"stage": "stage2a_cal", "seconds": 1200.0, "cost_usd": 25.0, "rc": 0}],
        }),
        encoding="utf-8",
    )
    (log_dir / "holdout_seal_ledger.json").write_text(
        json.dumps({
            "configured": True,
            "currently_sealed": sealed,
            "seal_status": "sealed" if sealed else "unlocked",
            "holdout_looks": 0 if sealed else 1,
        }),
        encoding="utf-8",
    )
    (app_dir / "output" / "calibration.json").write_text(
        json.dumps({
            "stage": "stage2a",
            "ess": 420.5,
            "rhat_max": 1.02,
            "convergence": {"H1": {"ess": 420.5, "rhat_max": 1.02}, "H2": {"ess": 380.0, "rhat_max": 1.03}},
            "ensemble_stacking": {"weights": {"H1": 0.65, "H2": 0.35}, "ensemble_mode": "stacked", "stacking_reliability": "high"},
        }),
        encoding="utf-8",
    )
    (app_dir / "v3_verify_cal_report.json").write_text(
        json.dumps({
            "stage": "cal",
            "ok": verify_ok,
            "hard_codes": [] if verify_ok else ["PIVOTAL_TARGET_MISS", "CONV_RHAT"],
            "hard_failures": [] if verify_ok else [
                "pivotal target 'target_beta' missed (claims=['claim_b']): modeled=0.10 vs observed=0.35",
                "fold R-hat=1.22 (>1.20) on token OPENAI_API_KEY=sk-proj-abc1234567890XYZ987654",
            ],
            "warnings": ["elevated rolling WAPE=0.68"],
            "metrics": {
                "train_wape": 0.24,
                "rolling_origin_wape": 0.68,
                "rolling_origin_host_persistence_wape": 1.05,
                "posterior_ess": 420.5,
                "max_rolling_fold_rhat": 1.22,
                "holdout_wape": 0.999,  # must be redacted when sealed!
                "pivotal_target_results": [
                    {"target_id": "target_alpha", "passed": True, "affected_claims": ["claim_a"]},
                    {"target_id": "target_beta", "passed": False, "affected_claims": ["claim_b"]},
                ],
            },
        }),
        encoding="utf-8",
    )
    (app_dir / "v3_verify_report.json").write_text(
        json.dumps({
            "stage": "full",
            "ok": True,
            "hard_codes": [],
            "hard_failures": [],
            "warnings": [],
            "metrics": {"holdout_wape": 0.18, "holdout_ci_coverage": 0.91},
        }),
        encoding="utf-8",
    )
    (app_dir / "output" / "pivotal_target_checks.json").write_text(
        json.dumps([
            {
                "target_id": "target_alpha",
                "observed_anchor": 100.0,
                "modeled_point": 95.0,
                "ci_low": 80.0,
                "ci_high": 115.0,
                "units": "count",
                "max_abs_error": 15.0,
                "abs_error": 5.0,
                "within_tolerance": True,
                "ci_covers_anchor": True,
            },
            {
                "target_id": "target_beta",
                "observed_anchor": 0.35,
                "modeled_point": 0.10,
                "ci_low": 0.02,
                "ci_high": 0.19,
                "units": "share",
                "max_abs_error": 0.12,
                "abs_error": 0.25,
                "within_tolerance": False,
                "ci_covers_anchor": False,
            },
        ]),
        encoding="utf-8",
    )
    (app_dir / "output" / "policy_gate.json").write_text(
        json.dumps({
            "policy_admitted": verify_ok,
            "ready_for_policy_runs": verify_ok,
            "policy_gate_reason": "admitted" if verify_ok else "generic_calibration_failed",
            "study_admission": "admit" if verify_ok else "block",
            "hard_codes": [] if verify_ok else ["PIVOTAL_TARGET_MISS"],
            "claim_tiers": {"claim_a": "high_confidence", "claim_b": "exploratory_withheld"},
        }),
        encoding="utf-8",
    )
    (app_dir / "cal_pre_policy_critique.json").write_text(
        json.dumps({
            "visual": {
                "verdict": "REVISE",
                "summary": "Regional shift underpredicted",
                "critical_issues": [
                    {
                        "id": "CAL-01",
                        "axis": "calibration_fit",
                        "severity": "HIGH",
                        "decision_impact": "pivotal_magnitude",
                        "affected_claims": ["claim_b"],
                        "claim": "Underpredicts regional response <script>alert(1)</script>",
                    }
                ],
            },
            "mechanistic": {"verdict": "APPROVE", "summary": "Mechanisms sound", "critical_issues": []},
        }),
        encoding="utf-8",
    )
    (app_dir / "cross_model_critique.json").write_text(
        json.dumps({
            "verdict": "REVISE",
            "summary": "Post-unlock holdout critique secret",
            "critical_issues": [{"id": "CM-01", "severity": "HIGH", "claim": "Holdout drift detected"}],
        }),
        encoding="utf-8",
    )
    (log_dir / "decision_trace.jsonl").write_text(
        "\n".join([
            json.dumps({
                "ts": "2026-12-16T10:00:00Z",
                "gate": "stage2a_g1_structural",
                "decision": "rollback_stop",
                "reason": "regressed_hard_failures:2->4",
                "elapsed_s": 1800.0,
                "total_cost_usd": 31.2,
                "inputs": {"prev_score": {"n_hard": 2}},
                "candidate": {"curr_score": {"n_hard": 4}},
            }),
            json.dumps({
                "ts": "2026-12-16T10:30:00Z",
                "gate": "stage2a5_pivotal_backtrack",
                "decision": "keep",
                "reason": "pivotal_issue_resolved_or_bounded",
                "elapsed_s": 3200.0,
                "total_cost_usd": 42.5,
                "inputs": {"prev_hards": 2, "before_open_pivotal": ["a", "b"]},
                "candidate": {"after_hards": 0, "after_open_pivotal": []},
            }),
        ]) + "\n",
        encoding="utf-8",
    )
    (log_dir / "stage2a5_pivotal_backtrack.log").write_text(
        "\n".join([
            json.dumps({"type": "system", "subtype": "init"}),
            json.dumps({
                "type": "assistant",
                "message": {
                    "content": [
                        {"type": "tool_use", "name": "Bash", "input": {"command": "python3 model/calibrate.py --token Bearer eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9"}},
                        {"type": "text", "text": "Running waste-free SMC sampler check."},
                    ]
                },
            }),
            "[calib:wf-smc] t=4 betas=[0.5,0.8,1.0] acc=0.42 med_ll=-12.3 evals=2400 elapsed=18.2s",
            json.dumps({"type": "item.started", "item": {"type": "command_execution", "command": "pytest -q"}}),
            json.dumps({"type": "tool_progress", "tool_name": "Bash", "elapsed_time_seconds": 124.5}),
            json.dumps({"type": "tool_progress", "tool_name": "Bash", "elapsed_time_seconds": 154.5}),
        ]) + "\n",
        encoding="utf-8",
    )
    return job_dir, app_dir, log_dir


def test_mask_secrets_and_bounded_log_tail(tmp_path: Path) -> None:
    raw = (
        "key=sk-ant-api03-secretvalue1234567890 "
        "gh=ghp_1234567890abcdefghij1234567890 "
        "hdr=Bearer tok_abcdef1234567890XYZ "
        "env MY_API_KEY=supersecret999 "
        "url=https://example.org/blob?sv=2024&sig=AbCdEfGhIjKlMnOpQrSt "
        "ok_val=42.5"
    )
    masked = cd._mask_secrets(raw)
    for leaked in (
        "secretvalue1234567890",
        "ghp_1234567890abcdefghij1234567890",
        "tok_abcdef1234567890XYZ",
        "supersecret999",
        "AbCdEfGhIjKlMnOpQrSt",
    ):
        assert leaked not in masked
    assert "[REDACTED]" in masked
    assert "ok_val=42.5" in masked

    # Bounded tail read on >200 KiB plain log & .log.gz
    big_log = tmp_path / "big.log"
    lines = [f"line-{i:05d} " + ("x" * 100) for i in range(2500)]
    big_log.write_text("\n".join(lines) + "\n", encoding="utf-8")
    tail = cd._read_log_tail(big_log, max_bytes=4096)
    assert len(tail.encode("utf-8")) <= 4096
    assert "line-02499" in tail
    assert "line-00000" not in tail

    big_gz = tmp_path / "big.log.gz"
    with gzip.open(big_gz, "wt", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    gz_tail = cd._read_log_tail(big_gz, max_bytes=4096)
    assert len(gz_tail.encode("utf-8")) <= 4096
    assert "line-02499" in gz_tail
    assert "line-00000" not in gz_tail

    # Symlink rejection
    sym = tmp_path / "sym.log"
    sym.symlink_to(big_log)
    assert cd._read_log_tail(sym) == ""


def test_extract_live_debug_respects_holdout_seal(tmp_path: Path) -> None:
    job_dir, app_dir, log_dir = _make_workspace(tmp_path, sealed=True, verify_ok=False)
    payload_sealed = cd.extract_workspace_payload(app_dir, log_dir=log_dir, job_dir=job_dir)
    dbg = payload_sealed["debug"]

    # Holdout seal must redact verify_full, holdout_wape in verify_cal, and cross_model_critique
    assert dbg["verify_full"]["present"] is False
    assert dbg["verify_full"]["redacted_while_sealed"] is True
    assert "holdout_wape" not in dbg["verify_cal"]["key_metrics"]
    assert all(f["source"] != "cross_model" for f in dbg["critic_findings"])

    # Secret scrubbing in verify hard failures & log tail
    assert "sk-proj-abc1234567890XYZ987654" not in " ".join(dbg["verify_cal"]["hard_failures"])
    assert "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9" not in json.dumps(dbg["live_activity"])

    # Heartbeat extracted without spamming recent_events
    hb = dbg["live_activity"]["heartbeat"]
    assert hb is not None
    assert hb["tool_name"] == "Bash"
    assert hb["elapsed_s"] == 154.5
    assert hb["active"] is True
    assert all("tool_progress" not in ev["text"] for ev in dbg["live_activity"]["recent_events"])
    assert any(ev["kind"] == "CALIB" for ev in dbg["live_activity"]["recent_events"])

    # Pivotal targets merged with affected_claims and misses sorted first
    piv = dbg["pivotal_targets"]
    assert len(piv) == 2
    assert piv[0]["target_id"] == "target_beta"
    assert piv[0]["passed"] is False
    assert piv[0]["claims"] == ["claim_b"]
    assert piv[1]["target_id"] == "target_alpha"
    assert piv[1]["passed"] is True

    # Summary counts & decision trace
    assert dbg["summary"]["n_hard_failures"] == 2
    assert dbg["summary"]["n_pivotal_miss"] == 1
    assert dbg["summary"]["n_rollbacks"] == 1
    assert len(dbg["repair_decisions"]) == 2
    assert payload_sealed["wape_summary"]["train"] == 0.24
    assert payload_sealed["wape_summary"]["rolling"] == 0.68

    # Unlocked run exposes verify_full and cross_model critique
    job_u, app_u, log_u = _make_workspace(tmp_path / "u", sealed=False, verify_ok=True)
    payload_unlocked = cd.extract_workspace_payload(app_u, log_dir=log_u, job_dir=job_u)
    dbg_u = payload_unlocked["debug"]
    assert dbg_u["verify_full"]["present"] is True
    assert dbg_u["verify_full"]["key_metrics"]["holdout_wape"] == 0.18
    assert any(f["source"] == "cross_model" for f in dbg_u["critic_findings"])


def test_discover_sweep_job_dirs_prioritizes_running_and_disambiguates(tmp_path: Path) -> None:
    sw_a = tmp_path / "sweep-old"
    sw_b = tmp_path / "sweep-live"
    _make_workspace(sw_a / "vm_jobs" / "ev-task", job_id="same-job-id", vm_state="completed", verify_ok=True)
    _make_workspace(sw_b / "vm_jobs" / "ev-task", job_id="same-job-id", vm_state="running", verify_ok=False)

    # Make completed sweep newer on mtime to verify running still wins sort priority
    old_state = sw_a / "vm_jobs" / "ev-task" / "same-job-id" / "state.json"
    future = time.time() + 120
    os.utime(old_state, (future, future))

    # Symlinked sweep should be ignored
    sym_sw = tmp_path / "sweep-sym"
    sym_sw.symlink_to(sw_b)

    pairs = cd.discover_sweep_job_dirs(sweeps_root=tmp_path, max_runs=10)
    assert len(pairs) == 2
    assert pairs[0][0] == "sweep-live"
    assert pairs[1][0] == "sweep-old"

    payload = cd.build_dashboard_payload(sweep_dirs=[sw_a, sw_b])
    assert len(payload["runs"]) == 2
    ids = [r["job_id"] for r in payload["runs"]]
    assert ids == ["sweep-live/same-job-id", "sweep-old/same-job-id"]
    assert payload["runs"][0]["title"].startswith("sweep-live")


def test_live_server_dispatch_security_and_live_refresh(tmp_path: Path) -> None:
    _job_dir, app_dir, log_dir = _make_workspace(tmp_path, sealed=True, verify_ok=False)

    # Reject non-loopback bind host
    with pytest.raises(ValueError, match="loopback"):
        cd.create_live_server(app_dir=app_dir, log_dir=log_dir, host="0.0.0.0", port=0)

    httpd, url = cd.create_live_server(app_dir=app_dir, log_dir=log_dir, host="127.0.0.1", port=0, poll_interval_s=5, cache_ttl_s=0.1)
    try:
        dispatch = httpd.dispatch_request  # type: ignore[attr-defined]
        assert url.startswith("http://127.0.0.1:")

        # 1. GET / -> HTML with LIVE_MODE = true and security headers
        st, ctype, body, hdrs = dispatch("GET", "/")
        assert st == 200
        assert "text/html" in ctype
        assert hdrs["Cache-Control"] == "no-store"
        assert hdrs["X-Content-Type-Options"] == "nosniff"
        assert "default-src 'none'" in hdrs["Content-Security-Policy"]
        html = body.decode("utf-8")
        assert "const LIVE_MODE = true;" in html
        assert "let POLL_MS = 5000;" in html
        assert "<script>alert(1)</script>" not in html

        # 2. GET /api/health
        st, _ct, body, _hdrs = dispatch("GET", "/api/health")
        assert st == 200
        health = json.loads(body.decode("utf-8"))
        assert health["ok"] is True
        assert health["live"] is True
        assert health["n_runs"] == 1

        # 3. GET /api/data initial state
        st, _ct, body, _hdrs = dispatch("GET", "/api/data")
        assert st == 200
        d1 = json.loads(body.decode("utf-8"))
        assert d1["runs"][0]["debug"]["verify_cal"]["ok"] is False
        assert d1["runs"][0]["debug"]["summary"]["n_hard_failures"] == 2

        # 4. Mutate disk state live -> verify /api/data?force=1 reflects updates immediately
        (app_dir / "v3_verify_cal_report.json").write_text(
            json.dumps({"stage": "cal", "ok": True, "hard_codes": [], "hard_failures": [], "warnings": [], "metrics": {"train_wape": 0.19}}),
            encoding="utf-8",
        )
        with (log_dir / "stage2a5_pivotal_backtrack.log").open("a", encoding="utf-8") as fh:
            fh.write("[v3] checkpoint refreshed cleanly\n")
        time.sleep(0.3)
        st, _ct, body, _hdrs = dispatch("GET", "/api/data?force=1")
        assert st == 200
        d2 = json.loads(body.decode("utf-8"))
        assert d2["runs"][0]["debug"]["verify_cal"]["ok"] is True
        assert d2["runs"][0]["debug"]["summary"]["n_hard_failures"] == 0
        assert any("checkpoint refreshed cleanly" in ev["text"] for ev in d2["runs"][0]["debug"]["live_activity"]["recent_events"])

        # 5. 404 on unknown path & 405 on POST
        assert dispatch("GET", "/does-not-exist")[0] == 404
        assert dispatch("POST", "/api/data")[0] == 405
    finally:
        httpd.server_close()


def test_live_http_server_real_loopback_socket(tmp_path: Path) -> None:
    _job_dir, app_dir, log_dir = _make_workspace(tmp_path, sealed=True, verify_ok=False)
    httpd, url = cd.create_live_server(app_dir=app_dir, log_dir=log_dir, host="127.0.0.1", port=0, poll_interval_s=5, cache_ttl_s=0.1)
    th = threading.Thread(target=httpd.serve_forever, daemon=True)
    th.start()
    try:
        try:
            with urllib.request.urlopen(url + "api/health", timeout=5) as resp:
                assert resp.status == 200
                health = json.loads(resp.read().decode("utf-8"))
                assert health["ok"] is True
        except urllib.error.URLError as exc:
            if isinstance(exc.reason, PermissionError):
                pytest.skip("Outbound loopback TCP connect blocked by OS sandbox")
            raise
        with urllib.request.urlopen(url, timeout=5) as resp:
            assert resp.status == 200
            assert resp.headers.get("Cache-Control") == "no-store"
            assert "const LIVE_MODE = true;" in resp.read().decode("utf-8")
        with pytest.raises(urllib.error.HTTPError) as exc405:
            urllib.request.urlopen(urllib.request.Request(url + "api/data", data=b"{}", method="POST"), timeout=5)
        assert exc405.value.code == 405
    finally:
        httpd.shutdown()
        httpd.server_close()
        th.join(timeout=3)


def test_static_offline_html_disables_live_mode(tmp_path: Path) -> None:
    _job_dir, app_dir, log_dir = _make_workspace(tmp_path, sealed=True, verify_ok=False)
    out = cd.render_calibration_dashboard(app_dir, log_dir=log_dir, out_path=tmp_path / "static.html")
    html = out.read_text(encoding="utf-8")
    assert "const LIVE_MODE = false;" in html
    assert "Live Debug &amp; Blockers" in html
    assert "<script>alert(1)</script>" not in html


def test_coiled_sweep_live_cli_parser() -> None:
    args = dmb_coiled_sweep.parse_args(["live", "--sweep", "sw1", "--sweep", "sw2", "--port", "9001", "--interval", "10", "--open"])
    assert args.cmd == "live"
    assert args.sweep == ["sw1", "sw2"]
    assert args.port == 9001
    assert args.interval == 10
    assert args.open_browser is True

    args_all = dmb_coiled_sweep.parse_args(["live", "--all", "--max-runs", "8"])
    assert args_all.cmd == "live"
    assert args_all.all is True
    assert args_all.max_runs == 8


def test_py310_ast_and_no_pep701_fstrings() -> None:
    repo = Path(__file__).resolve().parent.parent
    for rel in ("v3/calibration_dashboard.py", "v3/orchestrator.py", "cloud/dmb_coiled_sweep.py"):
        src = (repo / rel).read_text(encoding="utf-8")
        tree = ast.parse(src, filename=rel, feature_version=(3, 10))
        for node in ast.walk(tree):
            if isinstance(node, ast.JoinedStr):
                for val in node.values:
                    if isinstance(val, ast.FormattedValue):
                        seg = ast.get_source_segment(src, val.value) or ""
                        assert "\\" not in seg, f"PEP-701 backslash in f-string expression in {rel}:{val.lineno}: {seg!r}"
