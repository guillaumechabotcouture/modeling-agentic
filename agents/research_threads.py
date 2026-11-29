#!/usr/bin/env python3
"""Layer 3: parallel bounded research threads & append-only ticket board for v2 ratchet runs.

Enables horizontal scaling across specialized, disjoint research threads while keeping every
numerical result, data promotion, and spec/engine check strictly inside the deterministic harness:

  - Append-only ticket ledger: `research/tickets.jsonl` (harness-only, never agent-writable)
  - 5 disjoint thread archetypes (`research/<thread_id>/brief.json`):
      1. `data_forensics`        — surveillance/denominator acquisition + `data_audit`
      2. `literature_evidence`   — primary trial/efficacy/cost acquisition
      3. `model_calibration`     — calibration parameterization, pooling, `fit_holdout`
      4. `economics_frontier`    — comparators, accounting/perspectives, 2D price surfaces
      5. `redteam_alt_structure` — structural confounders, alternative mechanisms, decision tests
  - Deterministic harness merge: promotes `keep_fetches` via `agents.acquire.promote()` (`0444`),
    transitions addressed tickets to `proposed`, and publishes `research/synthesis_packet.json`.

All production reads/writes use `scripts/lib/safe_io.py` (`read_nofollow` / `write_nofollow`).
Zero disease- or geography-specific terms.

Usage:
    python3 agents/research_threads.py --self-test
"""
from __future__ import annotations

import concurrent.futures
import datetime as _dt
import json
import os
import re
import sys
from typing import Any

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(_HERE)
for _p in (_REPO, os.path.join(_REPO, "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from lib import safe_io as SIO  # noqa: E402

TICKETS_REL = "research/tickets.jsonl"
SYNTHESIS_REL = "research/synthesis_packet.json"
RESEARCH_PREFIX = "research/"

VALID_SEVERITIES = ("HIGH", "MEDIUM", "LOW")
VALID_STATUSES = ("open", "proposed", "verified", "rejected")
VALID_WANTED = frozenset({"population", "burden", "coverage", "trial_effect", "price", "context"})

ACQUIRE_MCP_TOOLS = ("mcp__acquire__list_sources", "mcp__acquire__search", "mcp__acquire__fetch")

THREAD_ORDER = (
    "data_forensics",
    "literature_evidence",
    "model_calibration",
    "economics_frontier",
    "redteam_alt_structure",
)

THREAD_SPECS: dict[str, dict[str, Any]] = {
    "data_forensics": {
        "id": "data_forensics",
        "owned_dir": "research/data_forensics/",
        "brief_rel": "research/data_forensics/brief.json",
        "uses_acquire": True,
        "uses_verify": True,
        "verify_tools": ("mcp__verify__data_audit",),
        "mcp_tools": ACQUIRE_MCP_TOOLS + ("mcp__verify__data_audit",),
        "wanted_kinds": ("population", "burden", "coverage", "context"),
        "focus": (
            "Audit input tables, stratum coverage, sparse counts, pagination truncation hints, and "
            "denominator alignment; fetch missing or filtered surveillance/demographic slices via "
            "allowlisted endpoints; recommend clean train/holdout splits and derivation repairs."
        ),
    },
    "literature_evidence": {
        "id": "literature_evidence",
        "owned_dir": "research/literature_evidence/",
        "brief_rel": "research/literature_evidence/brief.json",
        "uses_acquire": True,
        "uses_verify": False,
        "verify_tools": (),
        "mcp_tools": ACQUIRE_MCP_TOOLS,
        "wanted_kinds": ("trial_effect", "price", "context"),
        "focus": (
            "Locate primary empirical studies, randomized or observational trial arms, waning/efficacy "
            "bands, and unit cost citations via allowlisted literature/trial endpoints while strictly "
            "honoring any blinding or exclusion rules in the policy question."
        ),
    },
    "model_calibration": {
        "id": "model_calibration",
        "owned_dir": "research/model_calibration/",
        "brief_rel": "research/model_calibration/brief.json",
        "uses_acquire": False,
        "uses_verify": True,
        "verify_tools": ("mcp__verify__fit_holdout",),
        "mcp_tools": ("mcp__verify__fit_holdout",),
        "wanted_kinds": (),
        "focus": (
            "Diagnose calibration residuals, holdout WAPE/R2, bound hits, scale alignment (linear vs log), "
            "and sparse-stratum identifiability ridges using mcp__verify__fit_holdout; propose concrete "
            "pooling, parameterization, or holdout-split amendments."
        ),
    },
    "economics_frontier": {
        "id": "economics_frontier",
        "owned_dir": "research/economics_frontier/",
        "brief_rel": "research/economics_frontier/brief.json",
        "uses_acquire": False,
        "uses_verify": True,
        "verify_tools": ("mcp__verify__accounting",),
        "mcp_tools": ("mcp__verify__accounting",),
        "wanted_kinds": (),
        "focus": (
            "Verify comparator symmetry, events-vs-doses cost-driver scaling, health-system vs societal "
            "perspective totals, payer-tier pricing, and 2D price_surfaces proposals using "
            "mcp__verify__accounting."
        ),
    },
    "redteam_alt_structure": {
        "id": "redteam_alt_structure",
        "owned_dir": "research/redteam_alt_structure/",
        "brief_rel": "research/redteam_alt_structure/brief.json",
        "uses_acquire": False,
        "uses_verify": True,
        "verify_tools": ("mcp__verify__fit_holdout",),
        "mcp_tools": ("mcp__verify__fit_holdout",),
        "wanted_kinds": (),
        "focus": (
            "Stress-test structural assumptions, hidden confounders, alternative mechanisms, and "
            "fragile decision boundaries; propose high-value additive decision_tests or structural "
            "sensitivity amendments."
        ),
    },
}

_DATA_RE = re.compile(
    r"\b(acquir|truncat|dataset|surveill|denominat|csv|missing data|data_audit|sample size|census|rows|period|panel)\b",
    re.I,
)
_LIT_RE = re.compile(
    r"\b(trial|efficac|waning|literatur|dossier|citat|pmid|pmcid|nct|meta-analy|observational|study arm)\b",
    re.I,
)
_ECON_RE = re.compile(
    r"\b(cost|price|icer|nmb|cea|perspectiv|budget|willingness|wtp|surface|societal|comparator|account|dose|payer)\b",
    re.I,
)
_CAL_RE = re.compile(
    r"\b(calibrat|holdout|wape|residual|identifiab|bound|scale|pool|likelihood|fit|posterior|ridge|rmse)\b",
    re.I,
)


def _now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")


def valid_thread_id(tid: str) -> bool:
    return isinstance(tid, str) and tid in THREAD_SPECS


def route_finding_to_thread(finding: dict) -> str:
    """Deterministic disease-agnostic routing from a critic/verifier/owner finding to one thread archetype."""
    if not isinstance(finding, dict):
        return "redteam_alt_structure"
    explicit = str(finding.get("thread") or "").strip()
    if explicit in THREAD_SPECS:
        return explicit
    text = " ".join(
        str(finding.get(k) or "")
        for k in ("kind", "category", "source", "claim", "fix_requires", "goal")
    )
    source = str(finding.get("source") or "").lower()
    if "data_audit" in source or _DATA_RE.search(text):
        return "data_forensics"
    if _ECON_RE.search(text):
        return "economics_frontier"
    if _CAL_RE.search(text):
        return "model_calibration"
    if _LIT_RE.search(text):
        return "literature_evidence"
    if "redteam" in source:
        return "redteam_alt_structure"
    return "redteam_alt_structure"


def load_tickets(run_dir: str) -> list[dict]:
    """Read append-only `research/tickets.jsonl` and replay status events into current ticket records."""
    path = os.path.join(run_dir, TICKETS_REL)
    if not os.path.lexists(path):
        return []
    try:
        raw, st = SIO.read_nofollow(run_dir, TICKETS_REL)
        if st.st_nlink > 1:
            return []
        lines = raw.decode("utf-8", errors="replace").splitlines()
    except (FileNotFoundError, SIO.LinkRefused, OSError):
        return []

    by_id: dict[str, dict] = {}
    order: list[str] = []
    for ln in lines:
        s = ln.strip()
        if not s:
            continue
        try:
            row = json.loads(s)
        except ValueError:
            continue
        if not isinstance(row, dict):
            continue
        tid = str(row.get("id") or "").strip()
        if not tid:
            continue
        if row.get("event") == "status":
            cur = by_id.get(tid)
            if cur is not None:
                if row.get("status") in VALID_STATUSES:
                    cur["status"] = row["status"]
                if row.get("version_closed") is not None:
                    cur["version_closed"] = row["version_closed"]
                if row.get("updated_at"):
                    cur["updated_at"] = row["updated_at"]
                if row.get("note"):
                    cur["last_note"] = str(row["note"])
            continue
        if tid not in by_id:
            order.append(tid)
        by_id[tid] = dict(row)
    return [by_id[k] for k in order]


def _next_ticket_id(existing: list[dict]) -> str:
    hi = 0
    for t in existing:
        m = re.fullmatch(r"T-(\d+)", str(t.get("id") or ""))
        if m:
            hi = max(hi, int(m.group(1)))
    return f"T-{hi + 1:03d}"


def append_ticket(
    run_dir: str,
    *,
    source: str,
    thread: str,
    goal: str,
    severity: str = "HIGH",
    evidence: dict | None = None,
    version_opened: str = "v1",
    ticket_id: str | None = None,
) -> dict:
    """Append a new structured research/repair ticket to `research/tickets.jsonl`."""
    if thread not in THREAD_SPECS:
        raise ValueError(f"unknown research thread {thread!r} (expected one of {THREAD_ORDER})")
    sev = str(severity or "HIGH").upper()
    if sev not in VALID_SEVERITIES:
        raise ValueError(f"invalid ticket severity {severity!r}")
    goal_s = " ".join(str(goal or "").split()).strip()
    if not goal_s:
        raise ValueError("ticket goal must be non-empty")
    existing = load_tickets(run_dir)
    tid = str(ticket_id).strip() if ticket_id else _next_ticket_id(existing)
    now = _now()
    rec = {
        "id": tid,
        "source": str(source or "harness").strip(),
        "thread": thread,
        "severity": sev,
        "goal": goal_s[:500],
        "evidence": dict(evidence) if isinstance(evidence, dict) else {},
        "status": "open",
        "version_opened": str(version_opened or "v1"),
        "version_closed": None,
        "created_at": now,
        "updated_at": now,
    }
    line = (json.dumps(rec, sort_keys=True, default=str) + "\n").encode("utf-8")
    SIO.write_nofollow(run_dir, TICKETS_REL, line, append=True)
    return rec


def update_ticket_status(
    run_dir: str,
    ticket_id: str,
    status: str,
    *,
    version_closed: str | None = None,
    note: str = "",
) -> dict | None:
    """Append a status transition event for `ticket_id` in `research/tickets.jsonl`."""
    if status not in VALID_STATUSES:
        raise ValueError(f"invalid ticket status {status!r}")
    cur = {t["id"]: t for t in load_tickets(run_dir)}
    if ticket_id not in cur:
        return None
    ev = {
        "id": str(ticket_id),
        "event": "status",
        "status": status,
        "version_closed": version_closed,
        "note": str(note or "")[:300],
        "updated_at": _now(),
    }
    line = (json.dumps(ev, sort_keys=True, default=str) + "\n").encode("utf-8")
    SIO.write_nofollow(run_dir, TICKETS_REL, line, append=True)
    out = dict(cur[ticket_id])
    out["status"] = status
    if version_closed is not None:
        out["version_closed"] = version_closed
    out["updated_at"] = ev["updated_at"]
    return out


def tickets_from_findings(
    run_dir: str,
    findings: list[dict],
    *,
    version_opened: str = "v1",
) -> list[dict]:
    """Create open research tickets for findings not already tracked as open in `research/tickets.jsonl`."""
    existing = load_tickets(run_dir)
    open_fids = {
        str((t.get("evidence") or {}).get("finding_id") or "")
        for t in existing
        if t.get("status") == "open" and isinstance(t.get("evidence"), dict)
    }
    open_goals = {(t.get("thread"), str(t.get("goal") or "")[:120]) for t in existing if t.get("status") == "open"}
    created: list[dict] = []
    for f in findings or []:
        if not isinstance(f, dict):
            continue
        fid = str(f.get("id") or "").strip()
        if fid and fid in open_fids:
            continue
        thread = route_finding_to_thread(f)
        claim = str(f.get("claim") or f.get("goal") or "").strip()
        remedy = str(f.get("fix_requires") or "").strip()
        goal = f"{claim}" + (f" | Remedy: {remedy}" if remedy else "")
        goal = " ".join(goal.split()).strip()
        if not goal:
            continue
        if (thread, goal[:120]) in open_goals:
            continue
        sev = str(f.get("severity") or "HIGH").upper()
        if sev not in VALID_SEVERITIES:
            sev = "HIGH"
        src = str(f.get("source") or "critic").strip()
        if ":" not in src:
            src = f"critic:{src}"
        ev = {
            "finding_id": fid or None,
            "kind": f.get("kind"),
            "severity": sev,
        }
        rec = append_ticket(
            run_dir,
            source=src,
            thread=thread,
            goal=goal,
            severity=sev,
            evidence=ev,
            version_opened=version_opened,
        )
        created.append(rec)
        if fid:
            open_fids.add(fid)
        open_goals.add((thread, goal[:120]))
    return created


def _normalize_brief(thread_id: str, raw: Any, *, ok: bool, ticket_ids: list[str], note: str = "") -> dict:
    d = raw if isinstance(raw, dict) else {}
    findings = [str(x)[:400] for x in (d.get("findings") or []) if x] if isinstance(d.get("findings"), list) else []
    recs = (
        [str(x)[:400] for x in (d.get("recommendations") or []) if x]
        if isinstance(d.get("recommendations"), list) else []
    )
    keep_raw = d.get("keep_fetches") if isinstance(d.get("keep_fetches"), list) else d.get("keep")
    keep = [str(x).strip() for x in (keep_raw or []) if isinstance(x, str) and x.strip()] if isinstance(keep_raw, list) else []
    wmap_raw = d.get("wanted_map") if isinstance(d.get("wanted_map"), dict) else {}
    wmap: dict[str, list[str]] = {}
    for k, v in wmap_raw.items():
        if isinstance(v, list):
            wmap[str(k).strip()] = [str(x).strip() for x in v if isinstance(x, str) and x.strip()]
    ops = [op for op in (d.get("proposed_ops") or []) if isinstance(op, dict)] if isinstance(d.get("proposed_ops"), list) else []
    acq_w = [
        str(w).strip() for w in (d.get("acquire_wanted") or [])
        if isinstance(w, str) and str(w).strip() in VALID_WANTED
    ] if isinstance(d.get("acquire_wanted"), list) else []
    summary = str(d.get("summary") or d.get("notes") or note or "").strip()[:800]
    return {
        "schema": "research_brief/1",
        "thread_id": thread_id,
        "ok": bool(ok),
        "summary": summary,
        "findings": findings[:30],
        "recommendations": recs[:30],
        "keep_fetches": list(dict.fromkeys(keep)),
        "wanted_map": wmap,
        "proposed_ops": ops[:20],
        "acquire_wanted": list(dict.fromkeys(acq_w)),
        "ticket_ids": list(ticket_ids),
        "recorded_at": _now(),
    }


def _read_thread_brief(run_dir: str, thread_id: str) -> dict | None:
    rel = THREAD_SPECS[thread_id]["brief_rel"]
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


def _select_threads(
    tickets: list[dict],
    explicit_threads: list[str] | None,
    max_parallel: int,
) -> list[str]:
    if explicit_threads is not None:
        out: list[str] = []
        for t in explicit_threads:
            ts = str(t).strip()
            if ts not in THREAD_SPECS:
                raise ValueError(f"unknown research thread {ts!r}")
            if ts not in out:
                out.append(ts)
        return out[:max(1, int(max_parallel))]
    seen: list[str] = []
    # Prioritize HIGH severity tickets first, preserving THREAD_ORDER tie-break
    ranked = sorted(
        (t for t in tickets if t.get("status") == "open"),
        key=lambda t: (
            0 if t.get("severity") == "HIGH" else (1 if t.get("severity") == "MEDIUM" else 2),
            THREAD_ORDER.index(t["thread"]) if t.get("thread") in THREAD_ORDER else 99,
        ),
    )
    for t in ranked:
        th = str(t.get("thread") or "")
        if th in THREAD_SPECS and th not in seen:
            seen.append(th)
            if len(seen) >= max(1, int(max_parallel)):
                break
    return seen


def run_research_threads(
    run_dir: str,
    question: str,
    *,
    tasks,
    threads: list[str] | None = None,
    tickets: list[dict] | None = None,
    max_parallel: int = 3,
    budget_usd: float | None = None,
    round_tag: str = "r1",
    allowlist_path: str | None = None,
    acquire_promote: bool = True,
) -> dict:
    """Execute selected research threads concurrently with disjoint ownership and deterministic merge.

    Each thread may write ONLY inside `research/<thread_id>/`. After all threads complete, the harness
    deterministically promotes any `keep_fetches` from acquire-enabled threads via `agents.acquire.promote()`,
    marks addressed tickets `proposed`, and writes `research/synthesis_packet.json`.
    """
    all_tickets = list(tickets) if tickets is not None else load_tickets(run_dir)
    active = _select_threads(all_tickets, threads, max_parallel=max_parallel)
    if not active:
        return {
            "schema": "research_synthesis/1",
            "ok": True,
            "round_tag": round_tag,
            "threads": [],
            "briefs": {},
            "promoted": [],
            "recommendations": [],
            "proposed_ops": [],
            "acquire_wanted": [],
            "spent_usd": 0.0,
            "synthesis_path": None,
        }

    per_usd = round(float(budget_usd) / len(active), 4) if isinstance(budget_usd, (int, float)) and budget_usd > 0 else None

    def _run_one(tid: str) -> tuple[str, dict, float, bool]:
        spec = THREAD_SPECS[tid]
        t_tickets = [t for t in all_tickets if t.get("thread") == tid and t.get("status") == "open"]
        t_ids = [str(t["id"]) for t in t_tickets if t.get("id")]
        packet: dict[str, Any] = {
            "thread_id": tid,
            "focus": spec["focus"],
            "owned_dir": spec["owned_dir"],
            "brief_rel": spec["brief_rel"],
            "mcp_tools": list(spec["mcp_tools"]),
            "uses_acquire": bool(spec["uses_acquire"]),
            "uses_verify": bool(spec["uses_verify"]),
            "verify_tools": list(spec["verify_tools"]),
            "wanted_kinds": list(spec["wanted_kinds"]),
            "question": question,
            "round_tag": round_tag,
            "tickets": t_tickets,
        }
        if per_usd is not None:
            packet["_allowance_usd"] = per_usd
        res = tasks.run_thread(tid, question, run_dir, packet)
        disk_brief = _read_thread_brief(run_dir, tid)
        raw_out = disk_brief if isinstance(disk_brief, dict) else (res.output if isinstance(res.output, dict) else {})
        brief = _normalize_brief(tid, raw_out, ok=bool(res.ok), ticket_ids=t_ids, note=str(res.note or ""))
        # Ensure canonical brief.json is always persisted cleanly inside the thread's own directory
        SIO.write_nofollow(run_dir, spec["brief_rel"], json.dumps(brief, indent=2, default=str).encode("utf-8"), atomic=True)
        return tid, brief, float(getattr(res, "usd", 0.0) or 0.0), bool(res.ok)

    briefs: dict[str, dict] = {}
    spent = 0.0
    any_ok = False
    workers = min(max(1, int(max_parallel)), len(active))
    if workers == 1:
        for tid in active:
            t_id, br, usd, is_ok = _run_one(tid)
            briefs[t_id] = br
            spent = round(spent + usd, 4)
            any_ok = any_ok or is_ok
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            futs = {pool.submit(_run_one, tid): tid for tid in active}
            for fut in concurrent.futures.as_completed(futs):
                t_id, br, usd, is_ok = fut.result()
                briefs[t_id] = br
                spent = round(spent + usd, 4)
                any_ok = any_ok or is_ok

    # Deterministic harness promotion of any fetches selected by acquire-enabled threads
    promoted_files: list[str] = []
    promote_error: str | None = None
    keep_all: list[str] = []
    wmap_all: dict[str, list[str]] = {}
    for tid in active:
        if not THREAD_SPECS[tid]["uses_acquire"]:
            continue
        br = briefs.get(tid) or {}
        for fid in br.get("keep_fetches") or []:
            if fid not in keep_all:
                keep_all.append(fid)
        for fid, kinds in (br.get("wanted_map") or {}).items():
            if isinstance(kinds, list):
                merged = list(dict.fromkeys((wmap_all.get(fid) or []) + [k for k in kinds if k in VALID_WANTED]))
                wmap_all[fid] = merged

    if acquire_promote and keep_all:
        try:
            from agents import acquire as ACQ
            from agents import v2_sdk_tasks as SDK
            clean, bad = SDK._sanitize_acquire_output({"keep": keep_all, "wanted_map": wmap_all}, run_dir)
            if bad is not None:
                promote_error = bad
            elif clean and clean.get("keep"):
                res_p = ACQ.promote(
                    run_dir,
                    clean["keep"],
                    clean.get("wanted_map") or {},
                    allowlist_path=allowlist_path or ACQ.DEFAULT_ALLOWLIST,
                )
                promoted_files = [
                    str(item if isinstance(item, str) else (item.get("dest_rel") or item.get("path") or ""))
                    for item in (res_p.get("promoted") or [])
                    if (isinstance(item, str) and item)
                    or (isinstance(item, dict) and (item.get("dest_rel") or item.get("path")))
                ]
        except Exception as e:  # noqa: BLE001 -- fail closed without losing thread briefs
            promote_error = f"{type(e).__name__}: {e}"

    # Transition open tickets addressed by successful threads -> "proposed"
    for tid in active:
        br = briefs.get(tid) or {}
        if br.get("ok"):
            for tk_id in br.get("ticket_ids") or []:
                update_ticket_status(run_dir, tk_id, "proposed", note=f"brief written by {tid} ({round_tag})")

    merged_recs: list[str] = []
    merged_ops: list[dict] = []
    merged_wanted: list[str] = []
    for tid in active:
        br = briefs.get(tid) or {}
        for r in br.get("recommendations") or []:
            line = f"[{tid}] {r}"
            if line not in merged_recs:
                merged_recs.append(line)
        for op in br.get("proposed_ops") or []:
            if op not in merged_ops:
                merged_ops.append(op)
        for w in br.get("acquire_wanted") or []:
            if w not in merged_wanted:
                merged_wanted.append(w)

    synthesis = {
        "schema": "research_synthesis/1",
        "ok": any_ok,
        "round_tag": round_tag,
        "threads": list(active),
        "briefs": {tid: briefs[tid] for tid in active if tid in briefs},
        "promoted": promoted_files,
        "promote_error": promote_error,
        "recommendations": merged_recs[:60],
        "proposed_ops": merged_ops[:30],
        "acquire_wanted": merged_wanted,
        "spent_usd": spent,
        "synthesized_at": _now(),
        "synthesis_path": SYNTHESIS_REL,
    }
    SIO.write_nofollow(run_dir, SYNTHESIS_REL, json.dumps(synthesis, indent=2, default=str).encode("utf-8"), atomic=True)
    return synthesis


def _self_test() -> int:
    import tempfile
    import threading
    import yaml
    from agents import acquire as ACQ
    from agents import v2_sdk_tasks as SDK
    from agents.v2_tasks import StubTasks

    fails: list[str] = []

    def ok(cond: bool, msg: str) -> None:
        print(("PASS " if cond else "FAIL ") + msg)
        if not cond:
            fails.append(msg)

    with tempfile.TemporaryDirectory() as td:
        # RT1: Ticket ledger append/load/status lifecycle & deterministic disease-agnostic routing
        d1 = os.path.join(td, "rt1")
        os.makedirs(d1)
        t1 = append_ticket(d1, source="verifier:data_audit", thread="data_forensics",
                           goal="Resolve exact 5000-row pagination truncation", severity="HIGH")
        t2 = append_ticket(d1, source="critic:critique-domain", thread="economics_frontier",
                           goal="Verify events-vs-doses cost multiplier", severity="HIGH")
        created = tickets_from_findings(d1, [
            {"id": "D-010", "source": "critique-domain", "severity": "HIGH",
             "claim": "Holdout WAPE exceeds threshold and calibration parameters hit bounds.",
             "fix_requires": "Check scale and pool sparse strata"},
            {"id": "R-011", "source": "critique-redteam", "severity": "MEDIUM",
             "claim": "Primary trial efficacy waning horizon lacks source citation.",
             "fix_requires": "Verify primary trial arms"},
            {"id": "R-012", "source": "critique-redteam", "severity": "MEDIUM",
             "claim": "Unmeasured confounder could invert alternative structure.",
             "fix_requires": "Add structural decision test"},
        ])
        # Duplicate finding must not open duplicate ticket
        created_dup = tickets_from_findings(d1, [
            {"id": "D-010", "source": "critique-domain", "severity": "HIGH",
             "claim": "Holdout WAPE exceeds threshold and calibration parameters hit bounds.",
             "fix_requires": "Check scale and pool sparse strata"},
        ])
        update_ticket_status(d1, t1["id"], "verified", version_closed="v2", note="fixed in v2")
        loaded = load_tickets(d1)
        by_id = {t["id"]: t for t in loaded}
        ok(
            t1["id"] == "T-001" and t2["id"] == "T-002"
            and len(created) == 3 and len(created_dup) == 0
            and [c["thread"] for c in created] == ["model_calibration", "literature_evidence", "redteam_alt_structure"]
            and by_id["T-001"]["status"] == "verified" and by_id["T-001"]["version_closed"] == "v2"
            and by_id["T-002"]["status"] == "open",
            f"RT1 ticket ledger lifecycle, deduplication, and 5-way routing ({[c['thread'] for c in created]})",
        )

        # RT2: Disjoint PathPolicy write confinement for research_thread & harness-only files
        d2 = os.path.join(td, "rt2")
        os.makedirs(d2)
        own_df = (THREAD_SPECS["data_forensics"]["owned_dir"],)
        w_self = SDK.PathPolicy.write_allowed("research/data_forensics/brief.json", d2, own_df, kind="research_thread")
        w_cross = SDK.PathPolicy.write_allowed("research/model_calibration/brief.json", d2, own_df, kind="research_thread")
        w_tkt = SDK.PathPolicy.write_allowed(TICKETS_REL, d2, own_df, kind="research_thread")
        w_syn = SDK.PathPolicy.write_allowed(SYNTHESIS_REL, d2, own_df, kind="research_thread")
        w_spec = SDK.PathPolicy.write_allowed("decision_spec.yaml", d2, own_df, kind="research_thread")
        w_owner = SDK.PathPolicy.write_allowed("owner/steer_gate.json", d2, own_df, kind="research_thread")
        ok(
            w_self is None and w_cross is not None and w_tkt is not None
            and w_syn is not None and w_spec is not None and w_owner is not None,
            f"RT2 PathPolicy confines research_thread strictly to its own dir and blocks harness/owner files "
            f"(self={w_self}, cross={w_cross}, tkt={w_tkt}, owner={w_owner})",
        )

        # RT3: Concurrent 3-thread execution via ThreadPoolExecutor (barrier proves true concurrency)
        d3 = os.path.join(td, "rt3")
        os.makedirs(d3)
        append_ticket(d3, source="verifier:data_audit", thread="data_forensics", goal="Check data rows")
        append_ticket(d3, source="critic:critique-domain", thread="model_calibration", goal="Check holdout WAPE")
        append_ticket(d3, source="critic:critique-domain", thread="economics_frontier", goal="Check 2D price surface")
        bar = threading.Barrier(3, timeout=5.0)
        barrier_ok = {"reached": 0}
        bar_lock = threading.Lock()

        def _thread_handler(tid, _q, rd, pkt):
            bar.wait()
            with bar_lock:
                barrier_ok["reached"] += 1
            return {
                "summary": f"{tid} analyzed {len(pkt.get('tickets') or [])} ticket(s)",
                "findings": [f"{tid}: verified"],
                "recommendations": [f"apply {tid} fix"],
                "proposed_ops": [{"add": "analysis.decision_tests", "value": {"id": f"DT_{tid}"}}],
            }

        stub_t = StubTasks({"threads": _thread_handler, "usd": 0.15})
        syn = run_research_threads(d3, "Test parallel question?", tasks=stub_t, max_parallel=3, budget_usd=3.0)
        t_after = load_tickets(d3)
        ok(
            syn["ok"] and barrier_ok["reached"] == 3
            and len(syn["threads"]) == 3
            and abs(syn["spent_usd"] - 0.45) < 1e-6
            and os.path.isfile(os.path.join(d3, SYNTHESIS_REL))
            and all(os.path.isfile(os.path.join(d3, THREAD_SPECS[tid]["brief_rel"])) for tid in syn["threads"])
            and all(t["status"] == "proposed" for t in t_after),
            f"RT3 3 threads executed concurrently via ThreadPoolExecutor, wrote briefs/synthesis, and marked tickets proposed "
            f"(barrier={barrier_ok['reached']}, spent={syn['spent_usd']})",
        )

        # RT4: Deterministic acquire.promote() merge from data_forensics thread (offline fixture)
        d4 = os.path.join(td, "rt4")
        os.makedirs(d4)
        routes = {"/api/series.csv": (200, "text/csv", b"unit,year,cases\nu1,2023,42\nu1,2024,55\n", {})}
        with ACQ.AcquireFixtureServer(routes) as srv:
            al_doc = {
                "version": 1,
                "wanted_kinds": ["population", "burden", "coverage", "trial_effect", "price", "context"],
                "accepted_licences": ["CC-BY-4.0"],
                "sources": [{
                    "id": "fixture_surv",
                    "holds": "surveillance fixture",
                    "status": "enabled",
                    "requires_key": False,
                    "rate_limit": {"rps": 50},
                    "licence": {
                        "id": "CC-BY-4.0", "terms_url": "https://example.org/l",
                        "checked": "2026-01-01", "redistribution": "allowed",
                    },
                    "endpoints": {
                        "rows": {
                            "host": "127.0.0.1", "path_template": "/api/series.csv",
                            "allowed_content_types": ["text/csv"], "wanted_kinds": ["burden"],
                            "params": {},
                        },
                    },
                }],
            }
            al_p = os.path.join(td, "al_rt4.yaml")
            SIO.write_nofollow(td, "al_rt4.yaml", yaml.safe_dump(al_doc, sort_keys=False).encode("utf-8"), atomic=True)
            append_ticket(d4, source="verifier:data_audit", thread="data_forensics", goal="Fetch filtered series")

            def _df_fetch(tid, _q, rd, _pkt):
                f = ACQ.Fetcher(rd, al_p, resolver=lambda _h, _p: ["127.0.0.1"],
                                _allow_test_http=True, _test_port=srv.port, _allow_loopback_ip=True)
                res = f.fetch("fixture_surv", "rows", {}, wanted=["burden"])
                return {
                    "summary": "fetched series",
                    "keep_fetches": [res["short_id"]],
                    "wanted_map": {res["short_id"]: ["burden"]},
                    "recommendations": ["use promoted series in calibration"],
                }

            syn4 = run_research_threads(
                d4, "Promote test?", tasks=StubTasks({"threads": {"data_forensics": _df_fetch}}),
                allowlist_path=al_p,
            )
            prom_ok = (
                bool(syn4["promoted"])
                and syn4["promote_error"] is None
                and os.path.isfile(os.path.join(d4, ACQ.MANIFEST_REL))
                and all((os.stat(os.path.join(d4, p)).st_mode & 0o777) == 0o444 for p in syn4["promoted"])
            )
            ok(prom_ok, f"RT4 data_forensics keep_fetches promoted to 0444 with manifest ({syn4['promoted']}, err={syn4['promote_error']})")

    if fails:
        print(f"FAILED: {len(fails)} case(s)")
        return 1
    print("OK: all self-test cases passed.")
    return 0


if __name__ == "__main__":
    sys.exit(_self_test() if sys.argv[1:2] == ["--self-test"] else 2)
