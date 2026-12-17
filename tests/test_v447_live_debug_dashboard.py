"""Tests for v4.4.7 live progress & debug-mode dashboard, multi-sweep discovery, hardening, and Coiled live CLI."""
from __future__ import annotations

import ast
import gzip
import json
import os
import threading
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

import pytest

from cloud import dmb_coiled_sweep
from v3 import calibration_dashboard as cd
from v3.holdout_seal import _is_holdout_fit_split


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
            "stages": [
                {"stage": "stage2a_cal", "seconds": 1200.0, "cost_usd": 25.0, "rc": 0},
                {"stage": "stage2b_policy_report", "seconds": 600.0, "cost_usd": 10.0, "rc": 0},
            ],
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
    (app_dir / "output" / "calibration_fit.csv").write_text(
        "period,stratum,metric,split,observed,modeled,ci_low,ci_high\n"
        "2020,reg_a,cases,train,1000,999,950,1050\n"
        "2020,reg_b,cases,train,2,0,0,4\n"
        "2024,reg_a,cases,holdout_fold1,777666555,500,400,600\n",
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
            "warnings": [
                "elevated rolling WAPE=0.68",
                "high holdout WAPE=0.870 (>0.50) SENTINEL_HOLDOUT_WARN_9911",
            ],
            "metrics": {
                "train_wape": 0.24,
                "rolling_origin_wape": 0.68,
                "rolling_origin_host_persistence_wape": 1.05,
                "posterior_ess": 420.5,
                "max_rolling_fold_rhat": 1.22,
                "holdout_wape": 0.999,
                "pivotal_target_results": [
                    {"target_id": "target_alpha", "passed": True, "ci_covers": True, "affected_claims": ["claim_a"]},
                    {"target_id": "target_beta", "passed": False, "ci_covers": False, "affected_claims": ["claim_b"]},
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
                # Deliberately claim passing in agent JSON to test verifier precedence!
                "within_tolerance": True,
                "ci_covers_anchor": True,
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
            "summary": "Post-unlock critique SENTINEL_CROSSMODEL_8822",
            "critical_issues": [{"id": "CM-01", "severity": "HIGH", "claim": "SENTINEL_CROSSMODEL_8822"}],
        }),
        encoding="utf-8",
    )
    (app_dir / "output" / "claim_review.json").write_text(
        json.dumps({
            "source": "stage4_post_unlock",
            "findings": [
                {"review_id": "math:1", "review_source": "math", "severity": "HIGH", "status": "open", "claim": "SENTINEL_STAGE4_CLAIM_7733"},
            ],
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
            json.dumps({
                "ts": "2026-12-16T11:00:00Z",
                "gate": "stage3_verify",
                "decision": "keep",
                "reason": "SENTINEL_STAGE3_DECISION_6644",
                "elapsed_s": 4200.0,
                "total_cost_usd": 55.0,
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
            json.dumps({"type": "item.started", "item": {"type": "command_execution", "command": ("x" * 215) + " Bearer VerySecretToken987654321"}}),
            '{"type":"user","content":"TRUNCATED_JSON_WITH_ERROR_AND_SECRET',
            json.dumps({"type": "tool_progress", "tool_name": "Bash", "elapsed_time_seconds": 124.5}),
            json.dumps({"type": "tool_progress", "tool_name": "Bash", "elapsed_time_seconds": 154.5}),
        ]) + "\n",
        encoding="utf-8",
    )
    # Post-unlock log newer than stage2a5 — MUST be hidden while sealed!
    post_log = log_dir / "stage2b_policy_report.log"
    post_log.write_text("[v3] SENTINEL_POST_UNLOCK_LOG_5566 holdout_wape=0.18\n", encoding="utf-8")
    os.utime(post_log, (time.time() + 30, time.time() + 30))
    return job_dir, app_dir, log_dir


def test_mask_secrets_comprehensive_and_bounded_log_tail(tmp_path: Path) -> None:
    raw = (
        'key=sk-ant-api03-secretvalue1234567890 '
        'gh=ghp_1234567890abcdefghij1234567890 '
        'hdr=Bearer tok_abcdef1234567890+/= '
        'basic="Authorization: Basic dXNlcjpwYXNzMTIz" '
        'env MY_API_KEY="quotedsecret9999" '
        "DB_PASSWORD='singlequotedpass' "
        '{"api_key": "jsonsecretvalue12345"} '
        'AZURE_STORAGE_CONNECTION_STRING="DefaultEndpointsProtocol=https;AccountName=a;AccountKey=AbCdEfGhIjKlMnOpQrStUvWxYz==;" '
        'x-api-key: hypsecret123456 '
        'cmd --token cliTokenValue999 --password cliPassValue888 '
        'url=https://alice:topsecretpass@example.org/blob?sv=2024&sig=AbCdEfGhIjKlMnOpQrSt '
        'slack=xoxb-1234567890-abcdefghijk hf=hf_abcdefghijklmnopqrst '
        'ok_val=42.5'
    )
    masked = cd._mask_secrets(raw)
    for leaked in (
        "secretvalue1234567890",
        "ghp_1234567890abcdefghij1234567890",
        "tok_abcdef1234567890",
        "dXNlcjpwYXNzMTIz",
        "quotedsecret9999",
        "singlequotedpass",
        "jsonsecretvalue12345",
        "AbCdEfGhIjKlMnOpQrStUvWxYz==",
        "hypsecret123456",
        "cliTokenValue999",
        "cliPassValue888",
        "topsecretpass",
        "AbCdEfGhIjKlMnOpQrSt",
        "1234567890-abcdefghijk",
        "hf_abcdefghijklmnopqrst",
    ):
        assert leaked not in masked, f"Secret leaked: {leaked} in {masked}"
    assert "ok_val=42.5" in masked

    # Bounded tail read on >200 KiB plain log & .log.gz + gzip cap detection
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
    gz_tail, cap_hit = cd._read_log_tail_info(big_gz, max_bytes=4096)
    assert cap_hit is False
    assert "line-02499" in gz_tail
    _empty, cap_hit_small = cd._read_log_tail_info(big_gz, max_bytes=4096, max_gz_bytes=65536)
    assert cap_hit_small is True

    # Symlink rejection
    sym = tmp_path / "sym.log"
    sym.symlink_to(big_log)
    assert cd._read_log_tail(sym) == ""


def test_holdout_seal_total_isolation_and_conflict_fail_closed(tmp_path: Path) -> None:
    assert _is_holdout_fit_split("holdout_fold1") is True
    assert _is_holdout_fit_split("pre_holdout_fold1") is False
    assert _is_holdout_fit_split("rolling_val") is False

    job_dir, app_dir, log_dir = _make_workspace(tmp_path, sealed=True, verify_ok=False)
    payload_sealed = cd.extract_workspace_payload(app_dir, log_dir=log_dir, job_dir=job_dir)
    serialized = json.dumps(payload_sealed)
    html = cd.render_html_string(payload_sealed, live_mode=False)

    # Full-payload & HTML sentinel isolation across warnings, logs, claim review, decision trace, and fit splits!
    for sentinel in (
        "777666555",
        "SENTINEL_HOLDOUT_WARN_9911",
        "SENTINEL_CROSSMODEL_8822",
        "SENTINEL_STAGE4_CLAIM_7733",
        "SENTINEL_STAGE3_DECISION_6644",
        "SENTINEL_POST_UNLOCK_LOG_5566",
        "sk-proj-abc1234567890XYZ987654",
        "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9",
        "VerySecretToken",
        "TRUNCATED_JSON_WITH_ERROR_AND_SECRET",
    ):
        assert sentinel not in serialized, f"Leaked into payload: {sentinel}"
        assert sentinel not in html, f"Leaked into HTML: {sentinel}"

    dbg = payload_sealed["debug"]
    assert dbg["verify_full"]["present"] is False
    assert dbg["verify_full"]["redacted_while_sealed"] is True
    assert dbg["verify_cal"]["withheld_while_sealed"] >= 1
    assert "holdout_wape" not in dbg["verify_cal"]["key_metrics"]
    assert payload_sealed["active_stage"] == "stage2a5_pivotal_backtrack"

    # Authoritative verifier precedence: target_beta MUST be MISS despite agent JSON claiming within_tolerance=True!
    piv = dbg["pivotal_targets"]
    assert piv[0]["target_id"] == "target_beta"
    assert piv[0]["passed"] is False
    assert piv[0]["ci_covers_anchor"] is False
    assert dbg["summary"]["n_pivotal_pass"] == 1
    assert dbg["summary"]["n_pivotal_miss"] == 1

    # Conflicting seal metadata (stale unlocked ledger + sealed audit) MUST fail closed!
    (log_dir / "holdout_seal_ledger.json").write_text(
        json.dumps({"configured": True, "currently_sealed": False, "seal_status": "unlocked", "holdout_looks": 1}),
        encoding="utf-8",
    )
    (app_dir / "output" / "holdout_seal_audit.json").write_text(
        json.dumps({"currently_sealed": True, "seal_status": "sealed", "holdout_looks": 0}),
        encoding="utf-8",
    )
    p_conflict = cd.extract_workspace_payload(app_dir, log_dir=log_dir, job_dir=job_dir)
    assert p_conflict["seal_status"] == "sealed"
    assert "777666555" not in json.dumps(p_conflict)

    # Truncated/invalid ledger + unlocked audit MUST fail closed!
    (log_dir / "holdout_seal_ledger.json").write_text('{"currently_sealed": true', encoding="utf-8")
    (app_dir / "output" / "holdout_seal_audit.json").write_text(
        json.dumps({"currently_sealed": False, "seal_status": "unlocked", "holdout_looks": 1}),
        encoding="utf-8",
    )
    p_trunc = cd.extract_workspace_payload(app_dir, log_dir=log_dir, job_dir=job_dir)
    assert p_trunc["seal_status"] == "sealed"
    assert "777666555" not in json.dumps(p_trunc)

    # Agent-forged unlocked audit when host log_dir has no unlock MUST fail closed!
    (log_dir / "holdout_seal_ledger.json").unlink()
    (log_dir / "v3_run_meta.json").write_text(json.dumps({"status": "running"}), encoding="utf-8")
    p_forged = cd.extract_workspace_payload(app_dir, log_dir=log_dir, job_dir=job_dir)
    assert p_forged["seal_status"] == "sealed"
    assert "777666555" not in json.dumps(p_forged)

    # Symlinked log_dir pointing to unlocked dir MUST fail closed!
    job_u, app_u, log_u = _make_workspace(tmp_path / "u", sealed=False, verify_ok=True)
    sym_logs = tmp_path / "sym_logs"
    sym_logs.symlink_to(log_u)
    p_symlog = cd.extract_workspace_payload(app_dir, log_dir=sym_logs, job_dir=job_dir)
    assert p_symlog["seal_status"] == "sealed"

    # Truly unlocked workspace exposes verify_full, cross_model critique, and holdout rows
    p_unlocked = cd.extract_workspace_payload(app_u, log_dir=log_u, job_dir=job_u)
    assert p_unlocked["debug"]["verify_full"]["present"] is True
    assert p_unlocked["debug"]["verify_full"]["key_metrics"]["holdout_wape"] == 0.18
    assert any(f["source"] == "cross_model" for f in p_unlocked["debug"]["critic_findings"])


def test_compressed_decision_trace_pooled_wape_and_malformed_json_resilience(tmp_path: Path) -> None:
    job_dir, app_dir, log_dir = _make_workspace(tmp_path, sealed=True, verify_ok=False)
    # Replace decision_trace.jsonl with decision_trace.jsonl.gz
    raw_dt = (log_dir / "decision_trace.jsonl").read_text(encoding="utf-8")
    (log_dir / "decision_trace.jsonl").unlink()
    with gzip.open(log_dir / "decision_trace.jsonl.gz", "wt", encoding="utf-8") as fh:
        fh.write(raw_dt)
    # Corrupt verify_cal + supply non-list soft_caveats in policy_gate to verify pooled WAPE fallback & type safety
    (app_dir / "v3_verify_cal_report.json").write_text("{truncated", encoding="utf-8")
    (app_dir / "output" / "policy_gate.json").write_text(
        json.dumps({"policy_admitted": False, "soft_caveats": 123, "hard_codes": "not-a-list"}),
        encoding="utf-8",
    )
    payload = cd.extract_workspace_payload(app_dir, log_dir=log_dir, job_dir=job_dir)
    assert len(payload["debug"]["repair_decisions"]) == 2
    # Pooled WAPE on train rows (1000 vs 999 -> err=1; 2 vs 0 -> err=2): (1+2)/(1000+2) = 0.0030 (NOT unweighted 0.5005!)
    assert payload["wape_summary"]["train"] == pytest.approx(3.0 / 1002.0, abs=1e-4)
    assert payload["debug"]["policy_gate"]["soft_caveats"] == []
    assert payload["debug"]["policy_gate"]["hard_codes"] == []


def test_discover_sweep_confinement_stable_ids_and_static_unlimited(tmp_path: Path) -> None:
    sw_a = tmp_path / "sweep-old"
    sw_b = tmp_path / "sweep-live"
    outside = tmp_path / "outside_cluster"
    _make_workspace(outside, job_id="escaped-job", vm_state="running", verify_ok=True)
    _make_workspace(sw_a / "vm_jobs" / "cluster-1", job_id="same-job-id", vm_state="completed", verify_ok=True)
    _make_workspace(sw_a / "vm_jobs" / "cluster-2", job_id="same-job-id", vm_state="completed", verify_ok=True)
    _make_workspace(sw_b / "vm_jobs" / "cluster-1", job_id="same-job-id", vm_state="running", verify_ok=False)

    # Intermediate symlinked cluster directory MUST be rejected!
    (sw_b / "vm_jobs" / "evil-link").symlink_to(outside)

    # Symlinked sweep at root MUST be rejected!
    (tmp_path / "sweep-sym").symlink_to(sw_b)

    pairs = cd.discover_sweep_job_dirs(sweeps_root=tmp_path, max_runs=10)
    assert all("escaped-job" not in jd.name for _, jd in pairs)
    assert len(pairs) == 3
    assert pairs[0][0] == "sweep-live"

    # Stable non-colliding IDs even when two clusters inside one sweep share a job name
    payload = cd.build_dashboard_payload(sweep_dirs=[sw_a, sw_b])
    ids = [r["job_id"] for r in payload["runs"]]
    assert len(ids) == len(set(ids)) == 3
    assert "sweep-live/same-job-id" in ids
    assert "sweep-old/cluster-1/same-job-id" in ids
    assert "sweep-old/cluster-2/same-job-id" in ids

    # Input-driven stability: watching [sw_a, sw_empty] still prefixes sw_a so IDs never flip when sw_empty gets a job
    sw_empty = tmp_path / "sweep-empty"
    sw_empty.mkdir()
    p_one_ready = cd.build_dashboard_payload(sweep_dirs=[sw_a, sw_empty])
    assert all(r["job_id"].startswith("sweep-old/") for r in p_one_ready["runs"])

    # Static render_sweep_calibration_dashboard defaults to unlimited (17 jobs all rendered!)
    sw_many = tmp_path / "sweep-many"
    for i in range(17):
        _make_workspace(sw_many / "vm_jobs" / "c", job_id=f"j-{i:02d}", vm_state="completed", verify_ok=True)
    out_html = cd.render_sweep_calibration_dashboard(sw_many, out_path=tmp_path / "many.html")
    assert '"j-16"' in out_html.read_text(encoding="utf-8")


def test_live_server_security_headers_host_validation_and_template_order(tmp_path: Path) -> None:
    _job_dir, app_dir, log_dir = _make_workspace(tmp_path, sealed=True, verify_ok=False)

    # Template substitution order must NOT rewrite literal placeholders inside payload strings
    p_tok = cd.build_dashboard_payload(app_dir=app_dir, log_dir=log_dir, title="Literal __LIVE_MODE__ and __POLL_MS__")
    html_tok = cd.render_html_string(p_tok, live_mode=True, poll_interval_s=10)
    assert "Literal __LIVE_MODE__ and __POLL_MS__" in html_tok

    with pytest.raises(ValueError, match="loopback"):
        cd.create_live_server(app_dir=app_dir, log_dir=log_dir, host="0.0.0.0", port=0)

    httpd, url = cd.create_live_server(app_dir=app_dir, log_dir=log_dir, host="127.0.0.1", port=0, poll_interval_s=10, cache_ttl_s=0.1)
    try:
        dispatch = httpd.dispatch_request  # type: ignore[attr-defined]
        port = httpd.server_address[1]
        ok_hdrs = [("Host", f"127.0.0.1:{port}")]

        # Host-header DNS rebinding & duplicate Host checks
        assert dispatch("GET", "/api/data", [("Host", f"evil.example:{port}")])[0] == 403
        assert dispatch("GET", "/api/data", [("Host", f"127.0.0.1:{port}"), ("Host", f"127.0.0.1:{port}")])[0] == 400
        assert dispatch("GET", "/api/data", [])[0] == 400

        # Cross-origin / cross-site checks on /api/*
        assert dispatch("GET", "/api/data", ok_hdrs + [("Origin", "http://evil.example")])[0] == 403
        assert dispatch("GET", "/api/data", ok_hdrs + [("Sec-Fetch-Site", "cross-site")])[0] == 403

        # Origin-form request target validation
        assert dispatch("GET", "http://127.0.0.1/api/data", ok_hdrs)[0] == 400
        assert dispatch("GET", "//127.0.0.1/api/data", ok_hdrs)[0] == 400

        # Valid GET / with full security headers
        st, ctype, body, hdrs = dispatch("GET", "/", ok_hdrs)
        assert st == 200
        assert "text/html" in ctype
        assert hdrs["Cache-Control"] == "no-store"
        assert hdrs["X-Content-Type-Options"] == "nosniff"
        assert hdrs["X-Frame-Options"] == "DENY"
        assert "frame-ancestors 'none'" in hdrs["Content-Security-Policy"]
        html = body.decode("utf-8")
        assert "const LIVE_MODE = true;" in html
        assert "let POLL_MS = 10000;" in html
        assert "<script>alert(1)</script>" not in html

        # Lightweight HEAD & /api/health
        assert dispatch("HEAD", "/", ok_hdrs)[0] == 200
        st, _ct, body, _hdrs = dispatch("GET", "/api/health", ok_hdrs)
        assert st == 200 and json.loads(body.decode("utf-8"))["ok"] is True

        # Live disk mutation reflected immediately on ?force=1
        (app_dir / "v3_verify_cal_report.json").write_text(
            json.dumps({"stage": "cal", "ok": True, "hard_codes": [], "hard_failures": [], "warnings": [], "metrics": {"train_wape": 0.19}}),
            encoding="utf-8",
        )
        with (log_dir / "stage2a5_pivotal_backtrack.log").open("a", encoding="utf-8") as fh:
            fh.write("[v3] checkpoint refreshed cleanly\n")
        time.sleep(0.15)
        st, _ct, body, _hdrs = dispatch("GET", "/api/data?force=1", ok_hdrs)
        assert st == 200
        d2 = json.loads(body.decode("utf-8"))
        assert d2["runs"][0]["debug"]["verify_cal"]["ok"] is True
        assert any("checkpoint refreshed cleanly" in ev["text"] for ev in d2["runs"][0]["debug"]["live_activity"]["recent_events"])

        assert dispatch("GET", "/does-not-exist", ok_hdrs)[0] == 404
        assert dispatch("POST", "/api/data", ok_hdrs)[0] == 405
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
                assert json.loads(resp.read().decode("utf-8"))["ok"] is True
        except urllib.error.URLError as exc:
            if isinstance(exc.reason, PermissionError):
                pytest.skip("Outbound loopback TCP connect blocked by OS sandbox")
            raise
        with urllib.request.urlopen(url, timeout=5) as resp:
            assert resp.status == 200
            assert resp.headers.get("X-Frame-Options") == "DENY"
            assert "const LIVE_MODE = true;" in resp.read().decode("utf-8")
        # Real TCP Host-header rejection (DNS rebinding guard)
        req_bad_host = urllib.request.Request(url + "api/data", headers={"Host": "evil.example:8765"})
        with pytest.raises(urllib.error.HTTPError) as exc403:
            urllib.request.urlopen(req_bad_host, timeout=5)
        assert exc403.value.code == 403
    finally:
        httpd.shutdown()
        httpd.server_close()
        th.join(timeout=3)


def test_coiled_sweep_live_cli_and_path_resolution(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    args = dmb_coiled_sweep.parse_args(["live", "--sweep", "sw1", "--sweep", "sw2", "--port", "9001", "--interval", "10", "--open"])
    assert args.cmd == "live" and args.sweep == ["sw1", "sw2"] and args.port == 9001 and args.open_browser is True

    # Bare sweep name must resolve inside out_root (NEVER shadowed by CWD directory of the same name!)
    out_root = tmp_path / "out_root"
    cwd_dir = tmp_path / "cwd"
    (out_root / "v3").mkdir(parents=True)
    (cwd_dir / "v3").mkdir(parents=True)
    monkeypatch.chdir(cwd_dir)
    resolved = dmb_coiled_sweep._resolve_live_sweep_arg("v3", out_root)
    assert resolved == out_root / "v3"

    # Symlinked sweep under out_root must be refused
    (out_root / "sym_sw").symlink_to(cwd_dir)
    with pytest.raises(SystemExit, match="symlink"):
        dmb_coiled_sweep._resolve_live_sweep_arg("sym_sw", out_root)

    # pack CLI parser
    p_args = dmb_coiled_sweep.parse_args(["pack", "--sweep", "sw1", "--sweep", "sw2", "--out", "out.zip", "--include-media"])
    assert p_args.cmd == "pack" and p_args.sweep == ["sw1", "sw2"] and p_args.out == "out.zip" and p_args.include_media is True


def test_pack_run_bundle_scrubs_secrets_caches_holdout_and_roundtrips(tmp_path: Path) -> None:
    sw_dir = tmp_path / "sweep-share"
    job_dir, app_dir, log_dir = _make_workspace(sw_dir / "vm_jobs" / "cluster-a", job_id="job-share-1", vm_state="completed", sealed=True, verify_ok=False)

    # Inject a token into state.json, a scratch .pkl, a .env file, model code, and a PDF media file
    (job_dir / "state.json").write_text(
        json.dumps({"job_id": "job-share-1", "state": "done", "token": "SUPER_SECRET_TOKEN_XYZ", "cmd": "python run.py --api-key sk-proj-secret1234567890ABCD"}),
        encoding="utf-8",
    )
    (app_dir / "model").mkdir(exist_ok=True)
    (app_dir / "model" / "engine.py").write_text("def step(): return 1\n", encoding="utf-8")
    (app_dir / "model" / "_cache").mkdir(exist_ok=True)
    (app_dir / "model" / "_cache" / "blob.pkl").write_bytes(b"pickle-bytes")
    (app_dir / "output" / ".env").write_text("OPENAI_API_KEY=sk-proj-neverpackthis123456\n", encoding="utf-8")
    (app_dir / "data_collected").mkdir(exist_ok=True)
    (app_dir / "data_collected" / "manifest.json").write_text(
        json.dumps({"files": [{"filename": "series_train.csv", "source": "reg"}, {"filename": "series_unsplit.csv", "source": "reg"}]}),
        encoding="utf-8",
    )
    (app_dir / "data_collected" / "series_train.csv").write_text("year,val\n2020,10\n", encoding="utf-8")
    (app_dir / "data_collected" / "series_unsplit.csv").write_text("year,val\n2020,10\n2025,888999\n", encoding="utf-8")
    (app_dir / "data_collected" / "report.pdf").write_bytes(b"%PDF-1.4 fake pdf")
    (app_dir / "data_collected" / "data_forensics.md").write_text("SENTINEL_FORENSICS_SEALED_123\n", encoding="utf-8")

    out_zip = tmp_path / "shared_study.zip"
    zip_p, man = cd.pack_run_bundle(out_zip, sweep_dirs=[sw_dir], include_media=False)
    assert zip_p == out_zip and zip_p.is_file()
    assert len(man["runs"]) == 1 and man["runs"][0]["currently_sealed"] is True

    with zipfile.ZipFile(zip_p, "r") as zf:
        names = set(zf.namelist())
        assert "shared_study/calibration_dashboard.html" in names
        assert "shared_study/bundle_manifest.json" in names
        assert any(n.endswith("out/app/model/engine.py") for n in names)
        assert any(n.endswith("out/app/data_collected/series_train.csv") for n in names)
        assert not any(n.endswith("out/app/data_collected/series_unsplit.csv") for n in names)
        # Excluded: binary caches, secrets, raw PDF (include_media=False), and sealed post-unlock files
        assert not any(n.endswith("blob.pkl") for n in names)
        assert not any(n.endswith(".env") for n in names)
        assert not any(n.endswith("report.pdf") for n in names)
        assert not any(n.endswith("data_forensics.md") for n in names)
        assert not any("v3_verify_report.json" in n or "cross_model_critique.json" in n or "stage2b_policy_report" in n for n in names)
        # Scrubbed content across ALL text entries in the bundle!
        full_text = "\n".join(
            zf.read(n).decode("utf-8", errors="ignore")
            for n in names
            if not n.endswith(".png")
        )
        for forbidden in (
            "SUPER_SECRET_TOKEN_XYZ",
            "sk-proj-secret1234567890ABCD",
            "sk-proj-neverpackthis123456",
            "777666555",
            "SENTINEL_HOLDOUT_WARN_9911",
            "SENTINEL_CROSSMODEL_8822",
            "SENTINEL_STAGE4_CLAIM_7733",
            "SENTINEL_STAGE3_DECISION_6644",
            "SENTINEL_POST_UNLOCK_LOG_5566",
            "SENTINEL_FORENSICS_SEALED_123",
            "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9",
            "VerySecretToken",
        ):
            assert forbidden not in full_text, f"Forbidden secret/holdout leaked into bundle: {forbidden}"

        # Round-trip: unzipping the bundle and pointing build_dashboard_payload(--sweep-dir <unzipped>) works seamlessly!
        extract_dir = tmp_path / "unzipped"
        zf.extractall(extract_dir)
    bundle_root = extract_dir / "shared_study"
    rt_payload = cd.build_dashboard_payload(sweep_dirs=[bundle_root])
    assert len(rt_payload["runs"]) == 1
    rt_run = rt_payload["runs"][0]
    assert rt_run["seal_status"] == "sealed"
    assert len(rt_run["debug"]["repair_decisions"]) == 2
    assert rt_run["debug"]["pivotal_targets"][0]["passed"] is False

    # With include_media=True, PDFs are included cleanly
    out_zip_media = tmp_path / "shared_media.zip"
    cd.pack_run_bundle(out_zip_media, sweep_dirs=[sw_dir], include_media=True)
    with zipfile.ZipFile(out_zip_media, "r") as zf2:
        assert any(n.endswith("out/app/data_collected/report.pdf") for n in zf2.namelist())


def test_py310_ast_and_no_pep701_fstrings() -> None:
    repo = Path(__file__).resolve().parent.parent
    for rel in ("v3/calibration_dashboard.py", "v3/orchestrator.py", "v3/holdout_seal.py", "v3/handoff.py", "cloud/dmb_coiled_sweep.py"):
        src = (repo / rel).read_text(encoding="utf-8")
        tree = ast.parse(src, filename=rel, feature_version=(3, 10))
        for node in ast.walk(tree):
            if isinstance(node, ast.JoinedStr):
                for val in node.values:
                    if isinstance(val, ast.FormattedValue):
                        seg = ast.get_source_segment(src, val.value) or ""
                        assert "\\" not in seg, f"PEP-701 backslash in f-string expression in {rel}:{val.lineno}: {seg!r}"
                        assert "\n" not in seg, f"PEP-701 newline in f-string expression in {rel}:{val.lineno}: {seg!r}"
