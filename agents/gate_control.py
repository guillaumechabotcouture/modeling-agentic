#!/usr/bin/env python3
"""Layer 5: unified owner gate inspection, steering, and cryptographic sign-off CLI/API.

Shared control surface for local interactive runs (`--signoff owner`), automated runs
(`--signoff lead`), and MCP clients (Milestone 1 of the team control plane):

    python3 agents/gate_control.py inspect <run_dir>
    python3 agents/gate_control.py steer <run_dir> --gate SIGN|ENGINE_SIGN|OWNER_DECISION \\
        --action revise|ratchet|spawn_threads --note "..." [--threads t1,t2]
    python3 agents/gate_control.py approve <run_dir> --gate SIGN|ENGINE_SIGN|OWNER_DECISION \\
        [--note "..."] [--decision accept|decline] [--expect-sha256 HEX]
    python3 agents/gate_control.py --self-test

All writes under `owner/` use `scripts/lib/safe_io.py` (`write_nofollow` / `remove_nofollow`)
and `owner/` is harness-only in `agents/v2_sdk_tasks.py` (`HARNESS_PREFIXES`) so no LLM session
can forge or modify an owner steering instruction. Zero disease- or geography-specific terms.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import os
import sys
from typing import Any

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(_HERE)
for _p in (_REPO, os.path.join(_REPO, "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from lib import safe_io as SIO  # noqa: E402

OWNER_DIR = "owner"
STEER_GATE_REL = "owner/steer_gate.json"
STEER_HISTORY_REL = "owner/steer_history.jsonl"
RATCHET_MANIFEST_REL = "ratchet_manifest.json"

VALID_GATES = ("SIGN", "ENGINE_SIGN", "OWNER_DECISION")
VALID_ACTIONS = ("revise", "ratchet", "spawn_threads")
GATE_ACTIONS: dict[str, tuple[str, ...]] = {
    "SIGN": ("revise",),
    "ENGINE_SIGN": ("revise",),
    "OWNER_DECISION": ("ratchet", "spawn_threads"),
}

_KEY_ARTIFACTS = (
    "report.md",
    "results.md",
    "decision_spec.yaml",
    "evidence_dossier.yaml",
    "engine_build/admission_sheet.md",
    "engine_build/admission.json",
    "scope_signoff_request.json",
    "ratchet_manifest.json",
    "research/tickets.jsonl",
    "research/synthesis_packet.json",
    "analysis/calibration_diagnostics.json",
    "analysis/cost_effectiveness.yaml",
    "analysis/cea_price_surfaces.csv",
)


def _now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")


def _read_json_opt(run_dir: str, rel: str) -> dict | None:
    p = os.path.join(run_dir, rel)
    if not os.path.lexists(p):
        return None
    try:
        raw, st = SIO.read_nofollow(run_dir, rel)
        if st.st_nlink > 1:
            return None
        doc = json.loads(raw.decode("utf-8"))
        return doc if isinstance(doc, dict) else None
    except (OSError, ValueError, SIO.LinkRefused, UnicodeDecodeError):
        return None


def _list_artifacts(run_dir: str) -> dict[str, Any]:
    present = [rel for rel in _KEY_ARTIFACTS if os.path.isfile(os.path.join(run_dir, rel))]
    figs: list[str] = []
    fig_dir = os.path.join(run_dir, "figures")
    if os.path.isdir(fig_dir) and not os.path.islink(fig_dir):
        for fn in sorted(os.listdir(fig_dir)):
            if fn.lower().endswith((".png", ".svg", ".pdf")):
                figs.append(f"figures/{fn}")
    return {"files": present, "figures": figs}


def _detect_pause_gate(st_doc: dict | None) -> str | None:
    if not isinstance(st_doc, dict):
        return None
    state = str(st_doc.get("state") or "")
    paused = str(st_doc.get("paused") or "")
    if state == "SIGN" and paused == "awaiting_signoff":
        return "SIGN"
    if state == "ENGINE_SIGN" and paused == "awaiting_engine_signoff":
        return "ENGINE_SIGN"
    if state == "OWNER_DECISION" and paused == "awaiting_scope_signoff":
        return "OWNER_DECISION"
    return None


def _available_actions(st_doc: dict | None, pause_gate: str | None) -> list[str]:
    if not isinstance(st_doc, dict):
        return []
    state = str(st_doc.get("state") or "")
    if pause_gate == "SIGN":
        return ["approve:SIGN", "steer:SIGN:revise"]
    if pause_gate == "ENGINE_SIGN":
        return ["approve:ENGINE_SIGN", "steer:ENGINE_SIGN:revise"]
    if pause_gate == "OWNER_DECISION":
        return ["approve:OWNER_DECISION", "steer:OWNER_DECISION:ratchet", "steer:OWNER_DECISION:spawn_threads"]
    if state == "FINAL":
        return ["steer:OWNER_DECISION:ratchet", "steer:OWNER_DECISION:spawn_threads"]
    return []


def inspect_run(run_dir: str) -> dict[str, Any]:
    """Return a structured status, checkpoint, gate, ticket, and artifact summary for `run_dir`."""
    from agents import findings_ledger as FL
    from agents import research_threads as RT

    rd = os.path.abspath(run_dir)
    st_doc = _read_json_opt(rd, "run_state.json")
    meta = _read_json_opt(rd, "metadata.json") or {}
    manifest = _read_json_opt(rd, RATCHET_MANIFEST_REL)
    pending_steer = _read_json_opt(rd, STEER_GATE_REL)
    scope_req = _read_json_opt(rd, "scope_signoff_request.json")
    pause_gate = _detect_pause_gate(st_doc)

    open_findings: list[dict] = []
    try:
        led = FL.load(rd)
        for f in FL.open_findings(led):
            open_findings.append({
                "id": f.id,
                "severity": f.severity,
                "source": f.source,
                "kind": f.kind,
                "blocking": bool(f.blocking),
                "claim": str(f.claim or "")[:240],
                "fix_requires": str(f.fix_requires or "")[:240],
            })
    except Exception:  # noqa: BLE001
        open_findings = []

    open_tickets = [t for t in RT.load_tickets(rd) if t.get("status") == "open"]
    active_verified = (
        manifest.get("active_verified")
        if isinstance(manifest, dict) and manifest.get("active_verified")
        else (rd if os.path.isfile(os.path.join(rd, "results.md")) else None)
    )
    return {
        "schema": "gate_inspect/1",
        "run_dir": rd,
        "question": (st_doc or {}).get("question") or meta.get("question"),
        "state": (st_doc or {}).get("state"),
        "status": (st_doc or {}).get("status") or meta.get("status"),
        "paused": (st_doc or {}).get("paused"),
        "pause_gate": pause_gate,
        "signoff": (st_doc or {}).get("signoff") or meta.get("signoff"),
        "round": (st_doc or {}).get("round"),
        "max_rounds": (st_doc or {}).get("max_rounds"),
        "spent_usd": (st_doc or {}).get("spent_usd"),
        "budget_usd": (st_doc or {}).get("budget_usd"),
        "active_verified": active_verified,
        "ratchet_manifest": manifest,
        "pending_steer": pending_steer,
        "scope_request_pending": bool(isinstance(scope_req, dict) and scope_req.get("pending")),
        "open_findings": open_findings,
        "open_tickets": open_tickets,
        "artifacts": _list_artifacts(rd),
        "available_actions": _available_actions(st_doc, pause_gate),
    }


def steer_gate(
    run_dir: str,
    *,
    gate: str,
    action: str,
    note: str,
    requested_threads: list[str] | None = None,
    by: str = "owner",
) -> dict[str, Any]:
    """Validate and atomically record an owner steering directive in `owner/steer_gate.json`."""
    from agents import research_threads as RT

    if by != "owner":
        raise ValueError(f"only --by owner may steer a gate (got {by!r})")
    if gate not in VALID_GATES:
        raise ValueError(f"invalid gate {gate!r} (expected one of {VALID_GATES})")
    if action not in GATE_ACTIONS[gate]:
        raise ValueError(f"action {action!r} is not valid for gate {gate!r} (allowed: {GATE_ACTIONS[gate]})")
    note_clean = " ".join(str(note or "").split()).strip()
    if not note_clean:
        raise ValueError("steer note must be non-empty")

    threads_clean: list[str] = []
    for t in (requested_threads or ()):
        ts = str(t).strip()
        if not ts:
            continue
        if not RT.valid_thread_id(ts):
            raise ValueError(f"unknown research thread {ts!r} (expected one of {RT.THREAD_ORDER})")
        if ts not in threads_clean:
            threads_clean.append(ts)

    rd = os.path.abspath(run_dir)
    st_doc = _read_json_opt(rd, "run_state.json")
    if st_doc is None:
        raise ValueError(f"{rd} has no readable run_state.json")
    state = str(st_doc.get("state") or "")
    if gate == "SIGN" and state != "SIGN":
        raise ValueError(f"gate SIGN steer requires state SIGN (current state: {state!r})")
    if gate == "ENGINE_SIGN" and state != "ENGINE_SIGN":
        raise ValueError(f"gate ENGINE_SIGN steer requires state ENGINE_SIGN (current state: {state!r})")
    if gate == "OWNER_DECISION" and state not in ("OWNER_DECISION", "FINAL"):
        raise ValueError(f"gate OWNER_DECISION steer requires state OWNER_DECISION or FINAL (current state: {state!r})")

    doc = {
        "schema": "steer_gate/1",
        "gate": gate,
        "action": action,
        "note": note_clean[:2000],
        "requested_threads": threads_clean,
        "by": by,
        "at": _now(),
    }
    SIO.write_nofollow(rd, STEER_GATE_REL, json.dumps(doc, indent=2).encode("utf-8"), atomic=True)
    return doc


def consume_steer_gate(run_dir: str, expected_gate: str) -> dict[str, Any] | None:
    """Harness-only consumer for `owner/steer_gate.json` at `expected_gate`.

    Fail-closed: returns None if missing, hardlinked, malformed, signed by anyone other than
    `owner`, targeting another gate, or carrying an invalid action. On match, removes
    `owner/steer_gate.json` and appends an immutable audit entry to `owner/steer_history.jsonl`.
    """
    if expected_gate not in VALID_GATES:
        return None
    doc = _read_json_opt(run_dir, STEER_GATE_REL)
    if not isinstance(doc, dict):
        return None
    if doc.get("by") != "owner" or doc.get("gate") != expected_gate:
        return None
    if doc.get("action") not in GATE_ACTIONS.get(expected_gate, ()):
        return None
    note = str(doc.get("note") or "").strip()
    if not note:
        return None
    SIO.remove_nofollow(run_dir, STEER_GATE_REL, missing_ok=True)
    audit = dict(doc, consumed_at=_now())
    SIO.write_nofollow(
        run_dir,
        STEER_HISTORY_REL,
        (json.dumps(audit, sort_keys=True, default=str) + "\n").encode("utf-8"),
        append=True,
    )
    return audit


def approve_gate(
    run_dir: str,
    *,
    gate: str,
    note: str = "",
    by: str = "owner",
    decision: str = "accept",
    answers: dict | None = None,
    expect_sha256: str | None = None,
    expect_derivations_sha256: str | None = None,
) -> dict[str, Any]:
    """Delegate cryptographic gate sign-off to the canonical harness signer for `gate`."""
    if by != "owner":
        raise ValueError(f"only --by owner may approve a gate via gate_control (got {by!r})")
    if gate not in VALID_GATES:
        raise ValueError(f"invalid gate {gate!r} (expected one of {VALID_GATES})")
    rd = os.path.abspath(run_dir)
    if gate == "SIGN":
        from agents import analysis_backend as AB
        kw: dict[str, Any] = {}
        if expect_sha256:
            kw["expect_sha256"] = expect_sha256
        if expect_derivations_sha256:
            kw["expect_derivations_sha256"] = expect_derivations_sha256
        rec = AB.backend().sign(rd, by, note, **kw)
        return {"ok": True, "gate": gate, "by": by, "record": rec}
    if gate == "ENGINE_SIGN":
        from toolkit.engines.built import signoff as BSIG
        rec = BSIG.sign(rd, by, note=note)
        return {"ok": True, "gate": gate, "by": by, "record": rec}
    import scope_signoff as SS
    if answers is None and decision not in SS.DECISIONS:
        raise ValueError(f"decision must be one of {SS.DECISIONS} (got {decision!r})")
    rec = SS.sign(rd, by, answers=answers, all_decision=(None if answers else decision), note=note)
    return {"ok": True, "gate": gate, "by": by, "record": rec}


def _self_test() -> int:
    import tempfile
    import yaml
    from agents import stage_machine as SM
    from agents import v2_sdk_tasks as SDK
    from toolkit.spec import schema as SCH

    fails: list[str] = []

    def ok(cond: bool, msg: str) -> None:
        print(("PASS " if cond else "FAIL ") + msg)
        if not cond:
            fails.append(msg)

    with tempfile.TemporaryDirectory() as td:
        # GC1: inspect_run reports pause gate, artifacts, tickets, and available_actions
        d1 = os.path.join(td, "gc1")
        os.makedirs(d1)
        p0 = SCH.toy_spec(d1, n=6)
        raw = SCH.direct_toy(yaml.safe_load(open(p0, encoding="utf-8")))
        SIO.write_nofollow(d1, "decision_spec.yaml", yaml.safe_dump(raw, sort_keys=False).encode("utf-8"), atomic=True)
        st = SM.init_run(d1, "Inspect gate?", signoff="owner", derived_inputs=False)
        st.state = "SIGN"
        st.paused = "awaiting_signoff"
        SM.save_state(d1, st)
        info = inspect_run(d1)
        ok(
            info["state"] == "SIGN" and info["pause_gate"] == "SIGN"
            and "approve:SIGN" in info["available_actions"]
            and "steer:SIGN:revise" in info["available_actions"]
            and "decision_spec.yaml" in info["artifacts"]["files"],
            f"GC1 inspect_run reports SIGN pause gate, actions, and artifacts ({info['available_actions']})",
        )

        # GC2: steer_gate validation + atomic write + consume_steer_gate archival
        bad_raised = []
        for kw in (
            {"gate": "SIGN", "action": "ratchet", "note": "wrong action"},
            {"gate": "ENGINE_SIGN", "action": "revise", "note": "wrong state"},
            {"gate": "SIGN", "action": "revise", "note": "bad thread", "requested_threads": ["nonexistent"]},
            {"gate": "SIGN", "action": "revise", "note": "not owner", "by": "lead"},
        ):
            try:
                steer_gate(d1, **kw)
            except ValueError:
                bad_raised.append(True)
        sdoc = steer_gate(
            d1, gate="SIGN", action="revise",
            note="Add comparator B and narrow horizon", requested_threads=["data_forensics"],
        )
        # Wrong gate must not consume
        wrong_c = consume_steer_gate(d1, "ENGINE_SIGN")
        good_c = consume_steer_gate(d1, "SIGN")
        hist_lines = SIO.read_nofollow(d1, STEER_HISTORY_REL)[0].decode("utf-8").splitlines()
        ok(
            len(bad_raised) == 4
            and sdoc["gate"] == "SIGN" and sdoc["requested_threads"] == ["data_forensics"]
            and wrong_c is None
            and isinstance(good_c, dict) and good_c["note"] == "Add comparator B and narrow horizon"
            and not os.path.exists(os.path.join(d1, STEER_GATE_REL))
            and len(hist_lines) == 1,
            f"GC2 steer_gate validates strictly, writes atomically, and consume_steer_gate archives to steer_history.jsonl "
            f"(bad_raised={len(bad_raised)}, hist={len(hist_lines)})",
        )

        # GC3: approve_gate delegates cryptographically for SIGN and OWNER_DECISION
        from agents import analysis_backend as AB
        AB.backend("toolkit").pre_sign_problems(d1)
        app_sign = approve_gate(d1, gate="SIGN", note="GC3 owner approved")
        ok(
            app_sign["ok"] and os.path.isfile(os.path.join(d1, "decision_spec.signoff.json")),
            f"GC3a approve_gate(SIGN) writes cryptographic spec signoff ({app_sign.get('ok')})",
        )

        # OWNER_DECISION approval delegates to scope_signoff.sign
        import scope_signoff as SS
        d_od = os.path.join(td, "gc3_od")
        os.makedirs(d_od)
        st_od = SM.init_run(d_od, "OD approve?", signoff="owner", derived_inputs=False)
        st_od.state = "OWNER_DECISION"
        st_od.paused = "awaiting_scope_signoff"
        SM.save_state(d_od, st_od)
        req_doc = {
            "pending": True, "round": 1, "requested_at": _now(),
            "items": [{"finding": "D-001", "fingerprint": "fp1234", "kind": "critique_blocker", "claim": "c"}],
        }
        SIO.write_nofollow(d_od, SS.REQUEST, json.dumps(req_doc, indent=1).encode("utf-8"), atomic=True)
        app_od = approve_gate(d_od, gate="OWNER_DECISION", decision="accept", note="owner accepts D-001")
        ans_od, bad_od = SS.load_answers(d_od)
        ok(
            app_od["ok"] and not bad_od and ans_od.get("fp1234", {}).get("decision") == "accept",
            f"GC3b approve_gate(OWNER_DECISION) delegates cleanly to scope_signoff.sign ({ans_od})",
        )

        # GC4: PathPolicy blocks LLM writes to owner/steer_gate.json and owner/steer_history.jsonl
        w1 = SDK.PathPolicy.write_allowed(STEER_GATE_REL, d1, ("owner/",), kind="draft_spec")
        w2 = SDK.PathPolicy.write_allowed(STEER_HISTORY_REL, d1, ("owner/",), kind="fix")
        ok(w1 is not None and w2 is not None, f"GC4 PathPolicy refuses all LLM writes under owner/ ({w1}, {w2})")

    if fails:
        print(f"FAILED: {len(fails)} case(s)")
        return 1
    print("OK: all self-test cases passed.")
    return 0


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["--self-test"]:
        return _self_test()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    s_ins = sub.add_parser("inspect", help="Inspect run status, ratchet checkpoints, gates, tickets, and artifacts")
    s_ins.add_argument("run_dir")

    s_str = sub.add_parser("steer", help="Write an owner steering directive at a pause gate or FINAL checkpoint")
    s_str.add_argument("run_dir")
    s_str.add_argument("--gate", choices=VALID_GATES, required=True)
    s_str.add_argument("--action", choices=VALID_ACTIONS, required=True)
    s_str.add_argument("--note", required=True)
    s_str.add_argument("--threads", default="", help="Optional comma-separated list of research threads to spawn")
    s_str.add_argument("--by", choices=["owner"], default="owner")

    s_app = sub.add_parser("approve", help="Cryptographically sign off a paused gate")
    s_app.add_argument("run_dir")
    s_app.add_argument("--gate", choices=VALID_GATES, required=True)
    s_app.add_argument("--note", default="")
    s_app.add_argument("--decision", choices=["accept", "decline"], default="accept")
    s_app.add_argument("--by", choices=["owner"], default="owner")
    s_app.add_argument("--expect-sha256", default=None)
    s_app.add_argument("--expect-derivations-sha256", default=None)

    a = ap.parse_args(argv)
    try:
        if a.cmd == "inspect":
            print(json.dumps(inspect_run(a.run_dir), indent=2, default=str))
            return 0
        if a.cmd == "steer":
            req_t = [x.strip() for x in str(a.threads or "").split(",") if x.strip()]
            res = steer_gate(a.run_dir, gate=a.gate, action=a.action, note=a.note,
                             requested_threads=req_t, by=a.by)
            print(json.dumps(res, indent=2, default=str))
            return 0
        res = approve_gate(
            a.run_dir, gate=a.gate, note=a.note, by=a.by, decision=a.decision,
            expect_sha256=a.expect_sha256, expect_derivations_sha256=a.expect_derivations_sha256,
        )
        print(json.dumps(res, indent=2, default=str))
        return 0
    except ValueError as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
