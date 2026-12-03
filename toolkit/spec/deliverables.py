#!/usr/bin/env python3
"""Typed brief-to-artifact policy deliverable contract (`deliverables.yaml` -> `analysis/deliverables_audit.json`).

Disease-agnostic contract extracted from the policy question at `SPEC`, validated deterministically in-loop
by `mcp__spec__validate`, and audited against frozen `analysis/` artifacts + `models/claims_ledger.yaml`
after `ANALYZE` so neither `CRITIQUE` nor `WRITE` silently drops a requested comparator, standalone arm,
perspective, horizon, budget-impact schedule, threshold/cost-saving price, price surface, subgroup targeting
rule, or sensitivity analysis.
"""
from __future__ import annotations

import json
import os
import re
import sys
from collections.abc import Mapping
from typing import Any

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
_SCRIPTS_LIB = os.path.join(ROOT, "scripts", "lib")
if _SCRIPTS_LIB not in sys.path:
    sys.path.insert(0, _SCRIPTS_LIB)

import safe_io as SIO  # noqa: E402

DELIVERABLES_REL = "deliverables.yaml"
AUDIT_REL = "analysis/deliverables_audit.json"
PRODUCER = "toolkit.spec.deliverables"

ALLOWED_KINDS = (
    "comparator",
    "standalone_arm",
    "perspective",
    "horizon",
    "budget_impact",
    "threshold_price",
    "cost_saving_price",
    "price_surface",
    "subgroup_targeting",
    "sensitivity",
    "calibration_target",
    "other",
)
_ID_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_.-]{1,63}$")
_SEL_RE = re.compile(r"^([A-Za-z0-9_.-]+)\[([A-Za-z0-9_]+)=([^\]]+)\]$")


def _load_yaml_rel(run_dir: str, rel: str) -> Any | None:
    import yaml
    full = os.path.join(run_dir, rel)
    if not os.path.lexists(full):
        return None
    raw, st = SIO.read_nofollow(run_dir, rel)
    if st.st_nlink != 1:
        raise ValueError(f"{rel}: hardlinked file refused")
    return yaml.safe_load(raw.decode("utf-8"))


def _resolve_dotted(doc: Any, expr: str) -> tuple[bool, Any]:
    """Resolve a dotted path (`a.b.c`, `a.list[id=x].y`, `a.list.0`) inside `doc`."""
    cur = doc
    for seg in [s for s in str(expr).strip().split(".") if s]:
        m = _SEL_RE.match(seg)
        if m:
            key, fld, want = m.group(1), m.group(2), m.group(3)
            if not isinstance(cur, Mapping) or key not in cur or not isinstance(cur[key], list):
                return False, None
            hit = None
            for item in cur[key]:
                if isinstance(item, Mapping) and str(item.get(fld)) == want:
                    hit = item
                    break
            if hit is None:
                return False, None
            cur = hit
            continue
        if isinstance(cur, Mapping):
            if seg not in cur:
                return False, None
            cur = cur[seg]
        elif isinstance(cur, list):
            if not seg.isdigit():
                return False, None
            idx = int(seg)
            if idx < 0 or idx >= len(cur):
                return False, None
            cur = cur[idx]
        else:
            return False, None
    return True, cur


def _spec_refs_list(val: Any) -> list[str]:
    if isinstance(val, str) and val.strip():
        return [val.strip()]
    if isinstance(val, list):
        return [str(x).strip() for x in val if isinstance(x, str) and str(x).strip()]
    return []


def validate_deliverables(run_dir: str, spec_raw: Mapping | None = None) -> tuple[bool, list[str]]:
    """Validate optional `<run_dir>/deliverables.yaml` against schema and `decision_spec.yaml`.
    Returns `(True, [])` when `deliverables.yaml` is absent (backward compatibility for legacy runs)."""
    full = os.path.join(run_dir, DELIVERABLES_REL)
    if not os.path.lexists(full):
        return True, []
    try:
        doc = _load_yaml_rel(run_dir, DELIVERABLES_REL)
    except Exception as e:  # noqa: BLE001 -- fail closed on symlink/parse error
        return False, [f"{DELIVERABLES_REL}: unreadable ({type(e).__name__}: {e})"]

    if not isinstance(doc, Mapping) or not isinstance(doc.get("deliverables"), list):
        return False, [f"{DELIVERABLES_REL}: top-level mapping must contain a 'deliverables' list"]
    rows = doc["deliverables"]
    if not rows:
        return False, [f"{DELIVERABLES_REL}: 'deliverables' list must not be empty"]

    if spec_raw is None:
        try:
            loaded = _load_yaml_rel(run_dir, "decision_spec.yaml")
            spec_raw = loaded if isinstance(loaded, Mapping) else None
        except Exception:  # noqa: BLE001
            spec_raw = None

    probs: list[str] = []
    seen: set[str] = set()
    for idx, row in enumerate(rows):
        tag = f"{DELIVERABLES_REL}[{idx}]"
        if not isinstance(row, Mapping):
            probs.append(f"{tag}: entry must be a mapping")
            continue
        did = row.get("id")
        if not isinstance(did, str) or not _ID_RE.match(did):
            probs.append(f"{tag}: invalid id {did!r} (expected alphanumeric/underscore starting with a letter)")
        elif did in seen:
            probs.append(f"{tag}: duplicate deliverable id {did!r}")
        else:
            seen.add(did)
        kind = row.get("kind")
        if kind not in ALLOWED_KINDS:
            probs.append(f"{tag} ({did}): unknown kind {kind!r}; expected one of {list(ALLOWED_KINDS)}")
        desc = row.get("description")
        if not isinstance(desc, str) or not desc.strip():
            probs.append(f"{tag} ({did}): non-empty 'description' is required")
        decl = row.get("declined_reason")
        has_decl = isinstance(decl, str) and bool(decl.strip())
        refs = _spec_refs_list(row.get("spec_ref"))
        if not has_decl and not refs:
            probs.append(f"{tag} ({did}): must declare 'spec_ref' (dotted path in decision_spec.yaml) or 'declined_reason'")
        if spec_raw is not None and refs and not has_decl:
            for ref in refs:
                ok_r, _ = _resolve_dotted(spec_raw, ref)
                if not ok_r:
                    probs.append(f"{tag} ({did}): spec_ref {ref!r} does not resolve in decision_spec.yaml")
    return len(probs) == 0, probs


def _load_claim_ids(run_dir: str) -> list[str]:
    try:
        doc = _load_yaml_rel(run_dir, "models/claims_ledger.yaml")
    except Exception:  # noqa: BLE001
        return []
    if not isinstance(doc, Mapping):
        return []
    claims = doc.get("claims")
    if isinstance(claims, list):
        return [str(c.get("id")) for c in claims if isinstance(c, Mapping) and c.get("id")]
    if isinstance(claims, Mapping):
        return [str(k) for k in claims]
    return []


def _match_claims(claim_ids: list[str], patterns: list[str], limit: int = 4) -> list[str]:
    out: list[str] = []
    for pat in patterns:
        rx = re.compile(pat)
        for cid in claim_ids:
            if cid not in out and rx.search(cid):
                out.append(cid)
                if len(out) >= limit:
                    return out
    return out


def _check_artifact_delivery(
    kind: str,
    refs: list[str],
    run_dir: str,
    spec_raw: Mapping,
    cea_data: Mapping | None,
    claim_ids: list[str],
    has_manifest: bool,
) -> tuple[bool, list[str], str]:
    persps = (cea_data.get("perspectives") if isinstance(cea_data, Mapping) else None) or {}
    first_p = next(iter(persps.values()), {}) if isinstance(persps, Mapping) and persps else {}

    if kind in ("comparator", "standalone_arm"):
        comp_pkg = ((spec_raw.get("comparator") or {}).get("package")
                    if isinstance(spec_raw, Mapping) and isinstance(spec_raw.get("comparator"), Mapping) else None)
        target_tokens: list[str] = []
        for r in refs:
            rs = str(r).strip()
            if rs in ("comparator", "comparator.package") and isinstance(comp_pkg, str) and comp_pkg.strip():
                target_tokens.append(comp_pkg.strip())
            else:
                target_tokens.append(rs.split(".")[-1])
        if isinstance(first_p, Mapping) and isinstance(first_p.get("strategies"), Mapping):
            strats = set(first_p["strategies"].keys())
            hits = [t for t in target_tokens if t in strats]
            if hits:
                cids = _match_claims(claim_ids, [rf"^cea\.[^.]+\.{re.escape(h)}\." for h in hits])
                return True, cids, f"strategy {hits} computed in cost_effectiveness.yaml"
        if has_manifest:
            cids = _match_claims(claim_ids, [rf"(?:^|\.){re.escape(t)}(?:\.|$)" for t in target_tokens if t])
            if cids:
                return True, cids, f"referenced in claims ledger ({len(cids)} claim(s))"
        return False, [], f"strategy {target_tokens} not found in computed outputs"

    if kind == "perspective":
        target_tokens = [r.split(".")[-1] for r in refs]
        if isinstance(persps, Mapping) and persps:
            hits = [t for t in target_tokens if t in persps]
            if hits or any(r.endswith("perspectives") for r in refs):
                use = hits or list(persps.keys())
                cids = _match_claims(claim_ids, [rf"^cea\.{re.escape(p)}\." for p in use])
                return True, cids, f"perspective(s) {use} computed in cost_effectiveness.yaml"
        return False, [], f"perspective {target_tokens} missing from cost_effectiveness.yaml"

    if kind == "horizon":
        has_out = (
            os.path.isfile(os.path.join(run_dir, "analysis", "point.yaml"))
            or os.path.isfile(os.path.join(run_dir, "analysis", "cost_effectiveness.yaml"))
        )
        req_hids = []
        for r in refs:
            m = re.search(r"reporting_horizons\[id=([^\]]+)\]", str(r))
            if m and m.group(1).strip():
                req_hids.append(m.group(1).strip())
        if req_hids:
            hmap = cea_data.get("horizons") if isinstance(cea_data, Mapping) else None
            if isinstance(hmap, Mapping) and all(hid in hmap for hid in req_hids):
                cids = _match_claims(claim_ids, [rf"^cea\.horizon\.{re.escape(hid)}\." for hid in req_hids])
                return True, cids, f"reporting horizon(s) {req_hids} evaluated in cost_effectiveness.yaml"
            return False, [], f"reporting horizon(s) {req_hids} missing from cost_effectiveness.yaml"
        if has_manifest and has_out:
            cids = _match_claims(claim_ids, [r"^cea\.headline\.", r"^cea\.horizon\.", r"^headline\.", r"^plan\."])
            return True, cids, "horizon evaluated in completed analysis"
        return False, [], "analysis manifest or headline output missing"

    if kind == "budget_impact":
        bi = first_p.get("budget_impact") if isinstance(first_p, Mapping) else None
        be = cea_data.get("budget_envelopes") if isinstance(cea_data, Mapping) else None
        if (isinstance(bi, Mapping) and (bi.get("by_strategy") or bi.get("annual_by_payer"))) or isinstance(be, Mapping):
            cids = _match_claims(claim_ids, [r"^cea\.[^.]+\.(?:bi|budget_impact)\.", r"^cea\.envelope\."])
            return True, cids, "budget_impact/budget_envelopes computed in cost_effectiveness.yaml"
        return False, [], "budget_impact block missing from cost_effectiveness.yaml"

    def _named_price_ids() -> list[str]:
        found_p: list[str] = []
        for r in refs:
            m = re.search(r"prices\[id=([^\]]+)\]", str(r))
            if m and m.group(1).strip():
                found_p.append(m.group(1).strip())
        return found_p

    if kind == "threshold_price":
        prices = first_p.get("prices") if isinstance(first_p, Mapping) else None
        req_pids = _named_price_ids()
        if isinstance(prices, Mapping) and prices:
            if req_pids:
                missing_p = [pid for pid in req_pids if pid not in prices or not isinstance(prices.get(pid), Mapping)
                             or not (prices[pid].get("threshold") or prices[pid].get("threshold_vs_ref"))]
                if missing_p:
                    return False, [], f"requested price item(s) {missing_p} missing evaluated thresholds in cost_effectiveness.yaml"
                cids = _match_claims(claim_ids, [rf"^cea\.[^.]+\.{re.escape(pid)}\." for pid in req_pids])
                return True, cids, f"requested price threshold item(s) {req_pids} computed"
            cids = _match_claims(claim_ids, [r"^cea\.[^.]+\.[^.]+\.(?:vs_ref\.[^.]+\.)?[^.]+\.threshold$"])
            return True, cids, f"{len(prices)} price threshold item(s) computed"
        return False, [], "prices block missing from cost_effectiveness.yaml"

    if kind == "cost_saving_price":
        prices = first_p.get("prices") if isinstance(first_p, Mapping) else None
        req_pids = _named_price_ids()
        target_pids = req_pids if req_pids else (list(prices.keys()) if isinstance(prices, Mapping) else [])
        has_cs = False
        if isinstance(prices, Mapping) and target_pids:
            def _price_has_cs(pr_obj) -> bool:
                if not isinstance(pr_obj, Mapping):
                    return False
                if isinstance(pr_obj.get("cost_saving_vs_ref"), Mapping) and pr_obj["cost_saving_vs_ref"]:
                    return True
                for s_map in (pr_obj.get("threshold_vs_ref") or {}).values():
                    if isinstance(s_map, Mapping) and "cost_saving" in s_map:
                        return True
                return False

            if req_pids:
                has_cs = all(pid in prices and _price_has_cs(prices[pid]) for pid in req_pids)
            else:
                has_cs = any(_price_has_cs(prices[pid]) for pid in target_pids)
        if has_cs:
            pats = ([rf"^cea\.[^.]+\.{re.escape(pid)}\..*(?:cost_saving|zero_wtp)\." for pid in req_pids]
                    if req_pids else [r"\.(?:cost_saving|zero_wtp)\.(?:threshold|status)$"])
            cids = _match_claims(claim_ids, pats)
            return True, cids, "cost_saving (lambda=0) break-even price computed"
        return False, [], (f"cost_saving threshold price missing for {req_pids}" if req_pids
                           else "cost_saving threshold price missing from cost_effectiveness.yaml")

    if kind == "price_surface":
        surfs = first_p.get("price_surfaces") if isinstance(first_p, Mapping) else None
        if isinstance(surfs, Mapping) and surfs:
            cids = _match_claims(claim_ids, [r"^cea\.[^.]+\.surface\."])
            return True, cids, f"{len(surfs)} two-way price surface(s) computed"
        return False, [], "price_surfaces missing from cost_effectiveness.yaml"

    if kind == "subgroup_targeting":
        per_u = cea_data.get("per_unit") if isinstance(cea_data, Mapping) else None
        by_grp = ((cea_data.get("outcome_tables") or {}).get("by_group") if isinstance(cea_data, Mapping) else None)
        plan_blk = (cea_data.get("plan") or cea_data.get("allocation_addon")) if isinstance(cea_data, Mapping) else None
        addon_u = (plan_blk.get("per_unit") if isinstance(plan_blk, Mapping) else None)
        if per_u or by_grp or addon_u:
            cids = _match_claims(claim_ids, [r"^cea\.unit\.", r"^cea\.outcome\.[^.]+\.grp\."])
            return True, cids, "per-stratum / subgroup outputs computed"
        return False, [], "per_unit / subgroup outcomes missing from cost_effectiveness.yaml"

    if kind == "sensitivity":
        sw = cea_data.get("switching") if isinstance(cea_data, Mapping) else None
        has_sens = os.path.isfile(os.path.join(run_dir, "analysis", "sensitivity.yaml"))
        uq_doc = _load_yaml_rel(run_dir, "analysis/uncertainty.yaml")
        uq_data = (uq_doc.get("data") if isinstance(uq_doc, Mapping) and isinstance(uq_doc.get("data"), Mapping) else uq_doc)
        has_uq_draws = isinstance(uq_data, Mapping) and int(uq_data.get("draws") or 0) > 0
        if sw or has_sens or has_uq_draws:
            cids = _match_claims(claim_ids, [r"^cea\.dt\.", r"^dt\.", r"^uq\."])
            return True, cids, "switching / decision-test / uncertainty analysis computed"
        return False, [], "sensitivity / uncertainty outputs missing"

    if kind == "calibration_target":
        cal_csv = os.path.join(run_dir, "analysis", "calibration_fit.csv")
        if os.path.isfile(cal_csv) and os.path.getsize(cal_csv) > 0:
            cids = _match_claims(claim_ids, [r"^cal\."])
            return True, cids, "analysis/calibration_fit.csv computed"
        cal_doc = _load_yaml_rel(run_dir, "analysis/calibration.yaml")
        cal_data = (cal_doc.get("data") if isinstance(cal_doc, Mapping) and isinstance(cal_doc.get("data"), Mapping) else cal_doc)
        if (isinstance(cal_data, Mapping)
                and str(cal_data.get("method") or "") in ("posterior", "likelihood", "emulator_inversion")
                and (cal_data.get("diagnostics") or cal_data.get("observed_targets") or cal_data.get("targets"))):
            cids = _match_claims(claim_ids, [r"^cal\.", r"^calibration\."])
            return True, cids, f"analysis/calibration.yaml computed ({cal_data.get('method')})"
        return False, [], "analysis/calibration_fit.csv and calibrated analysis/calibration.yaml missing or empty"

    if has_manifest:
        return True, [], "spec_ref resolved and analysis completed"
    return False, [], "analysis manifest missing"


def audit_deliverables(run_dir: str, *, write: bool = True) -> dict:
    """Audit every declared requirement in `deliverables.yaml` against frozen `analysis/` artifacts and
    `models/claims_ledger.yaml`, writing `analysis/deliverables_audit.json` atomically."""
    full = os.path.join(run_dir, DELIVERABLES_REL)
    if not os.path.lexists(full):
        return {
            "schema": "deliverables_audit/1",
            "producer": PRODUCER,
            "status": "not_declared",
            "counts": {"delivered": 0, "missing": 0, "declined": 0},
            "items": [],
        }

    ok_val, val_probs = validate_deliverables(run_dir)
    doc = _load_yaml_rel(run_dir, DELIVERABLES_REL) if ok_val else None
    spec_raw = _load_yaml_rel(run_dir, "decision_spec.yaml") or {}
    cea_raw = _load_yaml_rel(run_dir, "analysis/cost_effectiveness.yaml")
    cea_data = (cea_raw.get("data") if isinstance(cea_raw, Mapping) and isinstance(cea_raw.get("data"), Mapping) else cea_raw)
    claim_ids = _load_claim_ids(run_dir)
    has_manifest = os.path.isfile(os.path.join(run_dir, "analysis", "manifest.json"))

    items: list[dict] = []
    counts = {"delivered": 0, "missing": 0, "declined": 0}
    if not ok_val or not isinstance(doc, Mapping):
        audit = {
            "schema": "deliverables_audit/1",
            "producer": PRODUCER,
            "status": "invalid",
            "problems": val_probs,
            "counts": counts,
            "items": [],
        }
    else:
        for row in doc.get("deliverables") or []:
            did = str(row["id"])
            kind = str(row["kind"])
            desc = str(row["description"]).strip()
            decl = row.get("declined_reason")
            refs = _spec_refs_list(row.get("spec_ref"))
            if isinstance(decl, str) and decl.strip():
                counts["declined"] += 1
                items.append({
                    "id": did,
                    "kind": kind,
                    "description": desc,
                    "status": "declined",
                    "declined_reason": decl.strip(),
                    "claims": [],
                })
                continue
            bad_refs = [r for r in refs if not _resolve_dotted(spec_raw, r)[0]]
            if bad_refs:
                counts["missing"] += 1
                items.append({
                    "id": did,
                    "kind": kind,
                    "description": desc,
                    "status": "missing",
                    "detail": f"unresolved spec_ref(s): {bad_refs}",
                    "claims": [],
                })
                continue
            ok_d, cids, detail = _check_artifact_delivery(
                kind, refs, run_dir, spec_raw, cea_data if isinstance(cea_data, Mapping) else None, claim_ids, has_manifest
            )
            st_lbl = "delivered" if ok_d else "missing"
            counts[st_lbl] += 1
            items.append({
                "id": did,
                "kind": kind,
                "description": desc,
                "spec_ref": refs,
                "status": st_lbl,
                "detail": detail,
                "claims": cids,
            })
        audit = {
            "schema": "deliverables_audit/1",
            "producer": PRODUCER,
            "status": "complete" if counts["missing"] == 0 else "incomplete",
            "counts": counts,
            "items": items,
        }

    if write:
        os.makedirs(os.path.join(run_dir, "analysis"), exist_ok=True)
        SIO.write_nofollow(run_dir, AUDIT_REL, (json.dumps(audit, indent=2) + "\n").encode("utf-8"), atomic=True)
    return audit


def format_deliverables_brief(run_dir: str, *, max_chars: int = 2400) -> str:
    """Compact checklist summary from `analysis/deliverables_audit.json` for `write` and `critique`."""
    full = os.path.join(run_dir, AUDIT_REL)
    if not os.path.lexists(full):
        return ""
    try:
        raw, st = SIO.read_nofollow(run_dir, AUDIT_REL)
        if st.st_nlink != 1:
            return ""
        doc = json.loads(raw.decode("utf-8"))
    except Exception:  # noqa: BLE001
        return ""
    items = doc.get("items") or []
    if not items:
        return ""
    c = doc.get("counts") or {}
    lines = [
        f"Brief deliverables contract ({doc.get('status')}: "
        f"{c.get('delivered', 0)} delivered, {c.get('missing', 0)} missing, {c.get('declined', 0)} declined):"
    ]
    for it in items:
        st_u = str(it.get("status", "?")).upper()
        cids = it.get("claims") or []
        tail = (
            f" -> claims: {', '.join(f'[CLAIM:{x}]' for x in cids[:3])}"
            if cids
            else (f" ({it.get('declined_reason') or it.get('detail') or ''})" if (it.get("declined_reason") or it.get("detail")) else "")
        )
        lines.append(f"- [{st_u}] `{it.get('id')}` ({it.get('kind')}): {it.get('description')}{tail}")
    out = "\n".join(lines)
    return out[:max_chars] + ("\n... [truncated]" if len(out) > max_chars else "")


def _self_test() -> int:
    import tempfile
    import yaml

    failed: list[str] = []

    def ok(cond: bool, msg: str) -> None:
        print(("PASS " if cond else "FAIL ") + msg)
        if not cond:
            failed.append(msg)

    with tempfile.TemporaryDirectory() as td:
        rd = os.path.realpath(td)
        # DL5: absent deliverables.yaml is clean no-op
        ok_a, p_a = validate_deliverables(rd)
        aud_a = audit_deliverables(rd, write=False)
        ok(ok_a and not p_a and aud_a["status"] == "not_declared", f"DL5 absent deliverables.yaml is clean no-op ({aud_a['status']})")

        spec = {
            "options": {"packages": {"ref": [], "arm_a": ["a"], "arm_ab": ["a", "b"]}},
            "cost_effectiveness": {
                "perspectives": ["health_system", "societal"],
                "prices": [{"id": "p_a", "cost_item": "c_a"}],
                "price_surfaces": [{"id": "s1", "x_price": "p_a", "y_price": "p_b"}],
            },
            "analysis": {"decision_tests": [{"id": "dt_waning"}]},
        }
        SIO.write_nofollow(rd, "decision_spec.yaml", yaml.safe_dump(spec).encode("utf-8"), atomic=True)

        # DL1: valid deliverables.yaml passes validation
        deliv = {
            "deliverables": [
                {"id": "d_arm_a", "kind": "standalone_arm", "description": "Standalone arm A", "spec_ref": "options.packages.arm_a"},
                {"id": "d_soc", "kind": "perspective", "description": "Societal perspective", "spec_ref": "cost_effectiveness.perspectives"},
                {"id": "d_bi", "kind": "budget_impact", "description": "5-yr budget impact", "spec_ref": "cost_effectiveness"},
                {"id": "d_cs", "kind": "cost_saving_price", "description": "Cost-saving price for A", "spec_ref": "cost_effectiveness.prices[id=p_a]"},
                {"id": "d_surf", "kind": "price_surface", "description": "2D price surface", "spec_ref": "cost_effectiveness.price_surfaces[id=s1]"},
                {"id": "d_sub", "kind": "subgroup_targeting", "description": "Subgroup targeting", "spec_ref": "options.packages.arm_a"},
                {"id": "d_decl", "kind": "other", "description": "Out-of-scope sub-cohort", "declined_reason": "No empirical sub-cohort data available"},
            ]
        }
        SIO.write_nofollow(rd, DELIVERABLES_REL, yaml.safe_dump(deliv).encode("utf-8"), atomic=True)
        ok_v, p_v = validate_deliverables(rd)
        ok(ok_v and not p_v, f"DL1 valid deliverables.yaml resolves all spec_refs cleanly ({p_v})")

        # DL4: audit maps delivered / missing / declined against frozen artifacts & claims ledger
        os.makedirs(os.path.join(rd, "analysis"), exist_ok=True)
        os.makedirs(os.path.join(rd, "models"), exist_ok=True)
        SIO.write_nofollow(rd, "analysis/manifest.json", b'{"ok": true}\n', atomic=True)
        cea_art = {
            "data": {
                "perspectives": {
                    "health_system": {
                        "strategies": {"ref": {}, "arm_a": {}, "arm_ab": {}},
                        "budget_impact": {"by_strategy": {"arm_a": {"net_total_vs_ref": 100.0}}},
                        "prices": {"p_a": {"threshold_vs_ref": {"arm_a": {"cost_saving": {"value": 5.0}}}}},
                        "price_surfaces": {"s1": {}},
                    },
                    "societal": {"strategies": {"ref": {}, "arm_a": {}, "arm_ab": {}}},
                },
            }
        }
        SIO.write_nofollow(rd, "analysis/cost_effectiveness.yaml", yaml.safe_dump(cea_art).encode("utf-8"), atomic=True)
        ledger = {
            "claims": [
                {"id": "cea.health_system.arm_a.cost"},
                {"id": "cea.societal.arm_a.cost"},
                {"id": "cea.health_system.bi.arm_a.net_total"},
                {"id": "cea.health_system.p_a.vs_ref.arm_a.cost_saving.threshold"},
                {"id": "cea.health_system.surface.s1.t1.n_switches"},
            ]
        }
        SIO.write_nofollow(rd, "models/claims_ledger.yaml", yaml.safe_dump(ledger).encode("utf-8"), atomic=True)
        aud = audit_deliverables(rd, write=True)
        by_id = {x["id"]: x for x in aud["items"]}
        ok(
            aud["status"] == "incomplete"
            and aud["counts"] == {"delivered": 5, "missing": 1, "declined": 1}
            and by_id["d_arm_a"]["status"] == "delivered" and by_id["d_arm_a"]["claims"]
            and by_id["d_cs"]["status"] == "delivered" and "cost_saving" in by_id["d_cs"]["claims"][0]
            and by_id["d_sub"]["status"] == "missing"
            and by_id["d_decl"]["status"] == "declined"
            and os.path.isfile(os.path.join(rd, AUDIT_REL)),
            f"DL4 audit classifies delivered/missing/declined accurately and writes audit JSON ({aud['counts']})",
        )

        # DL6: brief formatter includes claim refs and missing/declined tags
        brief = format_deliverables_brief(rd)
        ok("[DELIVERED]" in brief and "[MISSING]" in brief and "[DECLINED]" in brief and "[CLAIM:cea." in brief,
           f"DL6 format_deliverables_brief renders checklist with claims ({len(brief)} chars)")

        # DL7: exact prices[id=...] matching, subgroup_targeting accepts cea_data.plan, cost_saving_vs_ref + zero_wtp,
        # comparator ref dereference, and calibration_target backed by observed_targets calibration.yaml
        spec7 = {
            "comparator": {"package": "ref"},
            "calibration": {"method": "posterior", "observed_targets": [{"id": "t1"}]},
            "options": {"packages": {"ref": [], "arm_a": ["a"]}},
            "cost_effectiveness": {
                "perspectives": ["health_system"],
                "prices": [{"id": "p_a", "cost_item": "c_a"}, {"id": "p_b", "cost_item": "c_b"}],
            },
        }
        SIO.write_nofollow(rd, "decision_spec.yaml", yaml.safe_dump(spec7).encode("utf-8"), atomic=True)
        deliv7 = {
            "deliverables": [
                {"id": "d_tp_a", "kind": "threshold_price", "description": "Price A", "spec_ref": "cost_effectiveness.prices[id=p_a]"},
                {"id": "d_tp_b", "kind": "threshold_price", "description": "Price B", "spec_ref": "cost_effectiveness.prices[id=p_b]"},
                {"id": "d_cs_a", "kind": "cost_saving_price", "description": "Zero-WTP A", "spec_ref": "cost_effectiveness.prices[id=p_a]"},
                {"id": "d_sub_plan", "kind": "subgroup_targeting", "description": "Plan targeting", "spec_ref": "options.packages.arm_a"},
                {"id": "d_comp", "kind": "comparator", "description": "Baseline comparator", "spec_ref": "comparator"},
                {"id": "d_cal", "kind": "calibration_target", "description": "Posterior targets", "spec_ref": "calibration.observed_targets"},
            ]
        }
        SIO.write_nofollow(rd, DELIVERABLES_REL, yaml.safe_dump(deliv7).encode("utf-8"), atomic=True)
        cal7 = {"data": {"method": "posterior", "diagnostics": {"n_targets": 2}}}
        SIO.write_nofollow(rd, "analysis/calibration.yaml", yaml.safe_dump(cal7).encode("utf-8"), atomic=True)
        cea7 = {
            "data": {
                "plan": {"per_unit": {"u1": {"plan_package": "arm_a"}}},
                "perspectives": {
                    "health_system": {
                        "strategies": {"ref": {}, "arm_a": {}},
                        "prices": {
                            "p_a": {
                                "threshold_vs_ref": {"arm_a": {"t1": {"value": 10.0}}},
                                "cost_saving_vs_ref": {"arm_a": {"status": "threshold", "value": 4.0}},
                            },
                        },
                    },
                },
            }
        }
        SIO.write_nofollow(rd, "analysis/cost_effectiveness.yaml", yaml.safe_dump(cea7).encode("utf-8"), atomic=True)
        ledger7 = {"claims": [{"id": "cea.health_system.p_a.vs_ref.arm_a.zero_wtp.threshold"}]}
        SIO.write_nofollow(rd, "models/claims_ledger.yaml", yaml.safe_dump(ledger7).encode("utf-8"), atomic=True)
        aud7 = audit_deliverables(rd, write=False)
        b7 = {x["id"]: x for x in aud7["items"]}
        ok(
            b7["d_tp_a"]["status"] == "delivered"
            and b7["d_tp_b"]["status"] == "missing"
            and b7["d_cs_a"]["status"] == "delivered" and "zero_wtp" in (b7["d_cs_a"]["claims"] or [""])[0]
            and b7["d_sub_plan"]["status"] == "delivered"
            and b7["d_comp"]["status"] == "delivered"
            and b7["d_cal"]["status"] == "delivered",
            f"DL7 enforces exact price id matching, zero_wtp, plan targeting, comparator dereference, and observed_targets cal ({aud7['counts']})",
        )

        # DL2: bad spec_ref and missing both spec_ref/declined_reason rejected
        bad = {"deliverables": [{"id": "d_bad", "kind": "comparator", "description": "Bad", "spec_ref": "options.packages.nonexistent"},
                                {"id": "d_empty", "kind": "horizon", "description": "No ref"}]}
        SIO.write_nofollow(rd, DELIVERABLES_REL, yaml.safe_dump(bad).encode("utf-8"), atomic=True)
        ok_b, p_b = validate_deliverables(rd)
        ok((not ok_b) and len(p_b) == 2, f"DL2 unresolved spec_ref and missing ref/reason refused ({p_b})")

        # DL3: symlinked deliverables.yaml refused
        os.unlink(os.path.join(rd, DELIVERABLES_REL))
        ext = os.path.join(rd, "outside.yaml")
        SIO.write_nofollow(rd, "outside.yaml", b"deliverables: []\n", atomic=True)
        os.symlink(ext, os.path.join(rd, DELIVERABLES_REL))
        ok_s, p_s = validate_deliverables(rd)
        ok((not ok_s) and any("unreadable" in x for x in p_s), f"DL3 symlinked deliverables.yaml refused ({p_s})")

    if failed:
        print(f"FAIL: {len(failed)} test(s) failed")
        return 1
    print("OK: all self-test cases passed.")
    return 0


if __name__ == "__main__":
    if sys.argv[1:2] == ["--self-test"]:
        raise SystemExit(_self_test())
    print(__doc__)
