"""Claims ledger and results.md, rendered from the analysis artifacts (design §2).

The harness writes `models/claims_spec.yaml` (each claim names its source artifact and
field, never a value), builds `models/claims_ledger.yaml` with scripts/build_claims_ledger.py
(values resolved from the artifacts by scripts/lib/provenance.py), and renders `results.md`
from a harness template with scripts/render_claims.py. Interval claims carry
`interval: {level, covers, excludes}` from the spec, from which render_claims derives the label (lesson 6).
The writer's narrative cites the same claim ids.
"""
from __future__ import annotations

import os
import sys

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PRODUCER = "toolkit/analysis/claims.py"
SPEC_REL = os.path.join("models", "claims_spec.yaml")
GROUPS_LISTED = 40      # results.md lists at most this many groups' choices for a group-rule variant
GROUPS_SHOWN = 3        # results.md names the groups with the most units changing package in each decision test


def _scripts():
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    import build_claims_ledger
    import render_claims
    return build_claims_ledger, render_claims


def _cid(test_id) -> str:
    """A decision test's id in claim ids ([A-Za-z0-9_.-]): a test id may carry a parameter name such as z:<unit>."""
    import re
    return re.sub(r"[^A-Za-z0-9_.\-]", "_", str(test_id))


def _c(cid, kind, art, field, units="", **kw):
    return {"id": cid, "claim_kind": kind, "units": units, "source_artifact": art, "source_field": field,
            "produced_by": "harness", **kw}


def claim_spec(A, arts: dict, point: dict, uq: dict, stab: dict, dts: list, cal: dict, burden=None,
               anchor=None) -> list[dict]:
    o = A.primary
    cl = [_c("headline.point", "scalar", arts["point"], f"data.averted.{o}", o),
          _c("headline.median", "scalar", arts["uncertainty"], f"data.fixed_plan.{o}.median", o,
             interval=uq["interval"]),
          _c("cost.allocated", "currency", arts["point"], "data.cost_allocated", "USD"),
          _c("cost.allocatable", "currency", arts["point"], "data.budget_allocatable", "USD"),
          _c("units.total", "count", arts["point"], "data.n_units", "units"),
          _c("units.no_package", "count", arts["point"], "data.mix.no_package", "units"),
          _c("uq.draws", "count", arts["uncertainty"], "data.draws", "draws"),
          _c("uq.units_stable_90", "count", arts["uncertainty"], "data.units_same_package_in_90pct_of_draws", "units")]
    if point.get("plan_rule"):      # hb1 fix 11 (deliverable.plan: expected_value): the fixed plan's mean over the draws
        ho = A.spec["deliverable"]["headline"]["outcome"]      # the signed headline outcome (Codex r1 P1-5)
        cl += [_c(f"{'headline' if oc == ho else 'averted.' + oc}.mean", "scalar", arts["uncertainty"],
                  f"data.fixed_plan.{oc}.mean", oc, interval=uq["interval"]) for oc in A.outcomes]
        cl.append(_c("plan_rule.units_differ", "count", arts["point"], "data.plan_rule.n_units_differ", "units"))
    if (uq.get("affordability") or {}).get("draws"):     # F6 S1-1: the fixed plan's cost across the draws
        cl += [_c("uq.draws_over_budget", "count", arts["uncertainty"], "data.affordability.draws_over_budget", "draws"),
               _c("uq.share_over_budget", "scalar", arts["uncertainty"], "data.affordability.share_over_budget",
                  "share of draws"),
               _c("uq.fixed_plan_cost.median", "currency", arts["uncertainty"],
                  "data.affordability.fixed_plan_cost.median", "USD", interval=uq["interval"]),
               _c("uq.fixed_plan_cost.high", "currency", arts["uncertainty"],
                  "data.affordability.fixed_plan_cost.ci_high", "USD", interval=uq["interval"])]
    if point.get("reserve"):     # F6 S1-1b: the plan solved within a reserve so that it meets the affordability rule
        cl += [_c("reserve.fraction", "scalar", arts["point"], "data.reserve.fraction", "share of budget"),
               _c("reserve.usd", "currency", arts["point"], "data.reserve.reserve_usd", "USD"),
               _c("reserve.value_given_up", "scalar", arts["point"], "data.reserve.value_given_up", o)]
        if point["reserve"].get("value_given_up_pct") is not None:      # undefined when the objective is not positive
            cl.append(_c("reserve.value_given_up_pct", "percentage", arts["point"], "data.reserve.value_given_up_pct",
                         "%"))
    if (point.get("cost_floors") or {}).get("items"):     # F6 S1-3: incremental per-outcome costs floored at zero
        cl.append(_c("cost.floored_unit_packages.point", "count", arts["point"], "data.cost_floors.n_unit_packages",
                     "unit x package combinations"))
        if uq.get("cost_floors"):
            cl += [_c("cost.floored_unit_packages.draws_with_floors", "count", arts["uncertainty"],
                      "data.cost_floors.draws_with_floors", "draws"),
                   _c("cost.floored_unit_packages.draw_max", "count", arts["uncertainty"],
                      "data.cost_floors.max_unit_packages", "unit x package combinations")]
    for oc in A.outcomes[1:]:
        cl.append(_c(f"averted.{oc}.point", "scalar", arts["point"], f"data.averted.{oc}", oc))
        cl.append(_c(f"averted.{oc}.median", "scalar", arts["uncertainty"], f"data.fixed_plan.{oc}.median", oc,
                     interval=uq["interval"]))
    for c in A.spec["options"]["components"]:
        cl.append(_c(f"mix.{c}", "count", arts["point"], f"data.mix.{c}", "units"))
    if stab.get("folds"):
        cl += [_c("stability.value_lost_worst", "percentage", arts["stability"],
                  "data.metrics.total_benefit_loss_pct_worst_fold", "%"),
               _c("stability.value_verdict", "label", arts["stability"], "data.value_verdict"),
               _c("stability.identity_verdict", "label", arts["stability"], "data.verdict"),
               _c("stability.concordance_mean", "percentage", arts["stability"],
                  "data.metrics.package_concordance_pct_mean", "%")]
        m = stab["metrics"]       # F6 S1-5: what moves in the worst fold; stable provision apart from stable absence
        cl += [_c("stability.dollars_worst", "currency", arts["stability"], "data.metrics.dollars_moved_worst_fold", "USD"),
               _c("stability.population_worst", "scalar", arts["stability"],
                  "data.metrics.population_changed_worst_fold", "people")]
        if m.get("regret_pct_worst_fold") is not None:
            cl.append(_c("stability.regret_worst", "percentage", arts["stability"], "data.metrics.regret_pct_worst_fold",
                         "%"))
        if stab.get("components"):
            cl += [_c(f"stability.{k}", "count", arts["stability"], f"data.components.{k}", "unit-components")
                   for k in ("stable_provision", "stable_absence", "changed")]
        if stab["metrics"].get("rank_correlation_worst_fold") is not None:
            cl.append(_c("stability.rank_worst", "scalar", arts["stability"], "data.metrics.rank_correlation_worst_fold"))
    for j, d in enumerate(dts):
        tid = _cid(d["test_id"])
        cl.append(_c(f"dt.{tid}.verdict", "label", arts["decision_tests"], f"data.tests[{j}].verdict"))
        cl.append(_c(f"dt.{tid}.threshold", "percentage", arts["decision_tests"],
                     f"data.tests[{j}].threshold_pct", "%"))
        if d.get("status") != "not_run":
            f = f"data.tests[{j}]"
            cl += [_c(f"dt.{tid}.share", "percentage", arts["decision_tests"], f"{f}.share_pct", "%"),
                   _c(f"dt.{tid}.dollars", "currency", arts["decision_tests"], f"{f}.dollars_moved", "USD"),
                   _c(f"dt.{tid}.reallocated", "currency", arts["decision_tests"], f"{f}.dollars_reallocated", "USD"),
                   _c(f"dt.{tid}.population", "scalar", arts["decision_tests"], f"{f}.population_changed", "people")]
            if d.get("regret_share") is not None:      # undefined when the re-optimised objective is not positive
                cl.append(_c(f"dt.{tid}.regret_pct", "percentage", arts["decision_tests"], f"{f}.regret_pct", "%"))
            if d.get("regret") is not None:            # none when every value makes the point plan infeasible
                cl.append(_c(f"dt.{tid}.regret", "scalar", arts["decision_tests"], f"{f}.regret", A.primary))
            for k, _g in enumerate((d.get("units_changed_by_group") or [])[:GROUPS_SHOWN]):
                cl.append(_c(f"dt.{tid}.group{k}", "count", arts["decision_tests"],
                             f"{f}.units_changed_by_group[{k}].changed", "units"))
            # #248: what an outcome_ratio or burden_scale test set (its record's detail in the artifact)
            for k, _v in enumerate((d.get("outcome_ratio") or {}).get("values") or []):
                if _v == "engine":         # #251: the base adjustment removed, a case named in words, not a number
                    continue
                cl.append(_c(f"dt.{tid}.ratio{k}", "scalar", arts["decision_tests"],
                             f"{f}.detail.outcome_ratio.values[{k}]", "ratio"))
            bsr = d.get("burden_scale") or {}
            for k, _s in enumerate(bsr.get("shares") or []):
                cl.append(_c(f"dt.{tid}.share{k}", "scalar", arts["decision_tests"], f"{f}.detail.burden_scale.shares[{k}]",
                             "share"))
            for k, rid in enumerate(sorted(bsr.get("references") or {})):
                cl.append(_c(f"dt.{tid}.factor{k}", "scalar", arts["decision_tests"],
                             f"{f}.detail.burden_scale.references.{rid}.factor", "ratio"))
    for r in _spec_rows(A, claimable=True):     # spec-declared engine parameter values and the card values they replace
        n, f = r["name"], f"data.spec_values.{r['name']}"
        cl.append(_c(f"spec_value.{n}.value", "scalar", arts["engine"], f"{f}.value", r["units"]))
        cl.append(_c(f"spec_value.{n}.card_value", "scalar", arts["engine"], f"{f}.card_value", r["units"]))
        if r["card_range"]:
            cl.append(_c(f"spec_value.{n}.card_lo", "scalar", arts["engine"], f"{f}.card_range[0]", r["units"]))
            cl.append(_c(f"spec_value.{n}.card_hi", "scalar", arts["engine"], f"{f}.card_range[1]", r["units"]))
    if cal.get("method") == "emulator_inversion":
        cl.append(_c("calibration.clamped", "count", arts["calibration"], "data.diagnostics.clamped_units", "units"))
    elif cal.get("method") == "likelihood":
        cl.append(_c("calibration.dispersion", "scalar", arts["calibration"], "data.diagnostics.dispersion"))
    if burden:      # F6 S2-5: absolute burden against external estimates
        from toolkit.analysis import burden as BV
        cl += BV.claims(_c, arts["burden_validation"], burden)
    if anchor:      # F6 S2-5d: absolute burden anchored to external estimates
        from toolkit.analysis import burden as BV
        cl += BV.anchor_claims(_c, arts["burden_anchor"], anchor)
    if point.get("diagnostics"):
        cl += diagnostic_claims(
            _c, arts["point"], "data.diagnostics", arts.get("uncertainty"),
            point.get("diagnostics"), (uq.get("diagnostics") if isinstance(uq, dict) else None),
            A.comp, uq_interval=(uq.get("interval") if isinstance(uq, dict) else None),
        )
    return cl


def _claimable(name: str) -> bool:
    import re
    return bool(re.fullmatch(r"[A-Za-z0-9_\-]+", name))


def _trial_slug(tid: str) -> str:
    import re
    return re.sub(r"[^A-Za-z0-9_\-]+", "_", str(tid or "").strip()).strip("_") or "trial"


def load_admitted_trial_benchmarks(run_dir: str) -> dict | None:
    """Load admitted A8 held-out trial benchmark rows from `engine_build/admission.json` when present."""
    import json
    from toolkit.analysis.artifacts import _safe_io
    rel = "engine_build/admission.json"
    if not os.path.lexists(os.path.join(run_dir, rel)):
        return None
    try:
        raw, st = _safe_io().read_nofollow(run_dir, rel)
        if st.st_nlink > 1:
            return None
        doc = json.loads(raw.decode("utf-8"))
    except Exception:  # noqa: BLE001
        return None
    if not isinstance(doc, dict):
        return None
    a8 = (doc.get("checks") or {}).get("A8")
    rows = a8.get("rows") if isinstance(a8, dict) else None
    if not isinstance(rows, list) or not rows:
        return None
    clean_rows = []
    for r in rows:
        if not isinstance(r, dict) or not r.get("id"):
            continue
        band = r.get("band")
        clean_rows.append({
            "id": str(r["id"]),
            "computed": float(r["computed"]) if isinstance(r.get("computed"), (int, float)) else None,
            "band": [float(band[0]), float(band[1])] if isinstance(band, (list, tuple)) and len(band) == 2 else None,
            "status": str(r.get("status") or ""),
        })
    if not clean_rows:
        return None
    return {
        "engine_id": str(doc.get("engine_id") or ""),
        "snapshot_sha256": str(doc.get("snapshot_sha256") or ""),
        "status": str(a8.get("status") or ""),
        "passed": int(a8.get("passed") or 0),
        "total": int(a8.get("total") or len(clean_rows)),
        "trials": clean_rows,
    }


def trial_benchmark_claims(tb_path: str, tb: dict | None) -> list[dict]:
    """Claim specs for each admitted A8 trial benchmark row."""
    if not isinstance(tb, dict) or not tb.get("trials"):
        return []
    out = []
    for j, r in enumerate(tb["trials"]):
        slug = _trial_slug(r.get("id", f"t{j}"))
        if isinstance(r.get("computed"), (int, float)):
            out.append(_c(f"trial.{slug}.computed", "scalar", tb_path, f"data.trials[{j}].computed", ""))
        if r.get("status"):
            out.append(_c(f"trial.{slug}.status", "label", tb_path, f"data.trials[{j}].status"))
    return out


def trial_benchmark_markdown(tb: dict | None) -> list[str]:
    """results.md section for admitted A8 held-out trial benchmarks (numbers via claims)."""
    if not isinstance(tb, dict) or not tb.get("trials"):
        return []
    eid = tb.get("engine_id") or "built"
    snap = str(tb.get("snapshot_sha256") or "")[:12]
    lines = [
        "",
        "## Engine trial benchmarks (admitted)",
        "",
        f"Admitted agent-built engine `{eid}` (snapshot `{snap}`): "
        f"{tb.get('passed', 0)}/{tb.get('total', len(tb['trials']))} held-out trial benchmark(s) in band "
        f"(admission check A8 status: `{tb.get('status') or 'unknown'}`).",
        "",
        "| Trial | Computed | Published band | Status |",
        "|---|---:|---|---|",
    ]
    for j, r in enumerate(tb["trials"]):
        slug = _trial_slug(r.get("id", f"t{j}"))
        comp = f"[CLAIM:trial.{slug}.computed]" if isinstance(r.get("computed"), (int, float)) else "n/a"
        st = f"[CLAIM:trial.{slug}.status]" if r.get("status") else "n/a"
        band = r.get("band")
        btxt = f"[{band[0]:.4g}, {band[1]:.4g}]" if isinstance(band, list) and len(band) == 2 else "n/a"
        lines.append(f"| {r['id']} | {comp} | {btxt} | {st} |")
    lines.append("")
    return lines


def trial_benchmark_report_lines(run_dir: str) -> list[str]:
    """Harness-rendered trial benchmark block for report.md from analysis/trial_benchmarks.yaml."""
    p = os.path.join(run_dir, "analysis", "trial_benchmarks.yaml")
    if not os.path.isfile(p):
        return []
    try:
        doc = yaml.safe_load(open(p, encoding="utf-8")) or {}
        tb = doc.get("data") if isinstance(doc, dict) else None
    except Exception:  # noqa: BLE001
        return []
    if not isinstance(tb, dict) or not tb.get("trials"):
        return []
    eid = tb.get("engine_id") or "built"
    snap = str(tb.get("snapshot_sha256") or "")[:12]
    lines = [
        "## Engine trial benchmarks (admitted; rendered by the harness)",
        "",
        f"Engine `{eid}` (snapshot `{snap}`), admission check A8 (`{tb.get('status') or 'unknown'}`): "
        f"{tb.get('passed', 0)}/{tb.get('total', len(tb['trials']))} held-out trial benchmark(s) in band.",
        "",
        "| Trial | Computed | Published band | Status |",
        "|---|---:|---|---|",
    ]
    for r in tb["trials"]:
        comp = f"{float(r['computed']):.4g}" if isinstance(r.get("computed"), (int, float)) else "n/a"
        band = r.get("band")
        btxt = f"[{band[0]:.4g}, {band[1]:.4g}]" if isinstance(band, list) and len(band) == 2 else "n/a"
        lines.append(f"| {r.get('id', '?')} | {comp} | {btxt} | {r.get('status') or 'n/a'} |")
    lines.append("")
    return lines


def _spec_rows(A, claimable=False) -> list[dict]:
    """The spec's engine parameter values (toolkit/spec/engine_parameters.py); `claimable`: only those whose name a
    claim id can carry (the others are rendered with their values in results.md)."""
    from toolkit.spec import engine_parameters as PV
    return [r for r in PV.rows(A.spec, A.eng) if not claimable or _claimable(r["name"])]


def write(A, run_dir, arts, point, uq, stab, sens, dts, cal, emu_acc, pv=None, burden=None, anchor=None,
          voi=None, cea=None, trial_benchmarks=None, calibration_fit=None) -> dict:
    B, R = _scripts()
    from toolkit.analysis import calibration_fit as CFIT, cea as CEA, value_of_information as VOI
    spec = {"producer": PRODUCER, "produced_by": "harness",
            "claims": claim_spec(A, arts, point, uq, stab, dts, cal, burden, anchor) + variant_claims(A, arts, pv)
            + (VOI.claims(_c, arts["value_of_information"], voi) if voi is not None else [])
            + (CEA.claims(_c, arts["cost_effectiveness"], cea, A.spec, uq_interval=uq.get("interval"))
               if cea is not None else [])
            + (trial_benchmark_claims(arts["trial_benchmarks"], trial_benchmarks)
               if trial_benchmarks is not None and "trial_benchmarks" in arts else [])
            + (CFIT.claims(_c, arts["calibration_fit"], calibration_fit)
               if calibration_fit is not None and "calibration_fit" in arts else [])}
    from toolkit.analysis.artifacts import _safe_io
    _safe_io().write_nofollow(run_dir, SPEC_REL.replace(os.sep, "/"),
                              yaml.safe_dump(spec, sort_keys=False, width=120).encode(), atomic=True)
    doc, errs = B.write(run_dir)
    if errs or doc is None:
        raise RuntimeError(f"claims ledger: {errs}")
    if doc.get("unresolved"):
        raise RuntimeError(f"claims ledger: unresolved harness claims {doc['unresolved'][:3]}")
    claims = R.load_claims(os.path.join(run_dir, "models", "claims_ledger.yaml"))
    text = (results_template(A, point, uq, stab, sens, dts, cal, emu_acc, burden, anchor) + variants_markdown(A, pv)
            + ("\n" + "\n".join(CEA.results_lines(cea, A.spec)) if cea is not None else "")
            + ("\n" + "\n".join(VOI.results_lines(voi)) if voi is not None else "")
            + ("\n" + "\n".join(trial_benchmark_markdown(trial_benchmarks)) if trial_benchmarks is not None else "")
            + ("\n" + "\n".join(CFIT.results_lines(calibration_fit)) if calibration_fit is not None else ""))
    rendered, unresolved = R.render_text(text, claims)
    if unresolved:
        raise RuntimeError(f"results.md: unresolved claims {unresolved}")
    _safe_io().write_nofollow(run_dir, "results.md", rendered.encode("utf-8"), atomic=True)
    return {"n_claims": len(claims), "unresolved": doc.get("unresolved") or [], "ledger": "models/claims_ledger.yaml",
            "spec": SPEC_REL, "results": "results.md"}


def _fmt(x, d=3):
    if x is None:
        return "n/a"
    if isinstance(x, float):
        return f"{x:,.{d}g}" if abs(x) < 1e4 else f"{x:,.0f}"
    return str(x)


def attribute_simplifications(A) -> list[str]:
    """The engine card's limitation (and its sourced prior beside the run's) for the unit attribute the calibration
    moves (toolkit/spec/schema.py attribute_notes); [] when the card gives none. A card binding that cannot be read
    is stated in the section, not dropped (Codex r3 P2-2)."""
    from toolkit.spec import schema
    b, bad = schema.load_binding(A.eng)
    cal = A.spec.raw.get("calibration") or {}
    sc = schema.resolved_scale(A.spec) if schema.attribute_notes(cal, b) else None    # the scale the run used
    return schema.attribute_notes_markdown(schema.attribute_notes(cal, b, scale=sc), problems=bad)


def variant_claims(A, arts, pv) -> list[dict]:
    """F6 S1-6: each solved plan variant's value lost, dollars moved, unfunded units and units changing package."""
    out = []
    for j, v in enumerate((pv or {}).get("variants") or []):
        if v.get("status") not in ("solved", "evaluated"):
            continue
        f, c = f"data.variants[{j}]", f"variant.{v['id']}"
        out += [_c(f"{c}.value_lost", "scalar", arts["plan_variants"], f"{f}.value_lost", A.primary),
                _c(f"{c}.dollars", "currency", arts["plan_variants"], f"{f}.dollars_moved", "USD"),
                _c(f"{c}.reallocated", "currency", arts["plan_variants"], f"{f}.dollars_reallocated", "USD"),
                _c(f"{c}.no_package", "count", arts["plan_variants"], f"{f}.units_no_package", "units"),
                _c(f"{c}.units_changed", "count", arts["plan_variants"], f"{f}.units_changed", "units")]
        if v.get("value_lost_pct") is not None:      # undefined when the unconstrained objective is not positive
            out.append(_c(f"{c}.value_lost_pct", "percentage", arts["plan_variants"], f"{f}.value_lost_pct", "%"))
        if v.get("group_choices") is not None:
            out.append(_c(f"{c}.groups_none", "count", arts["plan_variants"], f"{f}.groups_none", "groups"))
        if v.get("status") == "evaluated":       # F6 S2-6: a fixed plan's cost against the budget and eligibility
            out += [_c(f"{c}.cost", "currency", arts["plan_variants"], f"{f}.cost", "USD"),
                    _c(f"{c}.budget_difference", "currency", arts["plan_variants"], f"{f}.cost_minus_budget", "USD"),
                    _c(f"{c}.ineligible", "count", arts["plan_variants"], f"{f}.units_ineligible", "units")]
            ss = v.get("same_spend") or {}      # review A2: against the optimum at the plan's own cost
            if ss.get("status") == "solved":
                out.append(_c(f"{c}.same_spend_gain", "scalar", arts["plan_variants"], f"{f}.same_spend.value_gain",
                              A.primary))
                if ss.get("value_gain_pct") is not None:
                    out.append(_c(f"{c}.same_spend_gain_pct", "percentage", arts["plan_variants"],
                                  f"{f}.same_spend.value_gain_pct", "%"))
        un = v.get("uncertainty")       # a fixed plan's, and each solved variant's, outcome and cost over the draws
        if un:
            out += [_c(f"{c}.averted_median", "scalar", arts["plan_variants"],
                       f"{f}.uncertainty.averted.{A.primary}.median", A.primary, interval=un["interval"]),
                    _c(f"{c}.cost_median", "currency", arts["plan_variants"],
                       f"{f}.uncertainty.affordability.fixed_plan_cost.median", "USD", interval=un["interval"]),
                    _c(f"{c}.draws_over_budget", "count", arts["plan_variants"],
                       f"{f}.uncertainty.affordability.draws_over_budget", "draws")]
    if pv:
        out.append(_c("variant.unconstrained.no_package", "count", arts["plan_variants"],
                      "data.unconstrained.units_no_package", "units"))
    return out


def variants_markdown(A, pv) -> str:
    """results.md section for the plan variants: words from code, numbers from claims."""
    if not pv:
        return ""
    hv = pv["headline"]
    L = ["", "## Plan variants", "",
         "Each rule variant is solved on the point outcomes and costs within the same budget as the headline plan; "
         "each fixed plan is evaluated as given on the same outcomes and costs, whatever it costs. Each is "
         "compared with the unconstrained plan (units with no package there: [CLAIM:variant.unconstrained.no_package]). "
         + ("The headline plan is the unconstrained plan." if hv == "unconstrained" else
            f"The headline plan is the variant {hv}, as the spec states (analysis.plan_variants.headline)."), "",
         f"| Variant | Rule | Value lost ({A.primary}) | Value lost (% of the unconstrained plan) | Dollars moved between "
         "components | Dollars reallocated between units | Units changing package | Units with no package |",
         "|---|---|---|---|---|---|---|---|"]
    for v in pv["variants"]:
        c = f"variant.{v['id']}"
        if v.get("status") not in ("solved", "evaluated"):
            L.append(f"| {v['id']} | {v['text']} | not solved: {v.get('reason', '')} | | | | | |")
            continue
        L.append(f"| {v['id']} | {v['text']} | [CLAIM:{c}.value_lost] | "
                 + (f"[CLAIM:{c}.value_lost_pct]" if v.get("value_lost_pct") is not None else "n/a")
                 + f" | [CLAIM:{c}.dollars] | [CLAIM:{c}.reallocated] | [CLAIM:{c}.units_changed] | [CLAIM:{c}.no_package] |")
    for v in pv["variants"]:        # each solved variant's cost over the uncertainty draws, against the budget
        af = (v.get("uncertainty") or {}).get("affordability") or {}
        if v.get("status") != "solved" or not af:
            continue
        c, rule = f"variant.{v['id']}", af.get("rule") or {}
        L += ["", f"{v['id']} over the uncertainty draws: {A.primary} averted [CLAIM:{c}.averted_median], cost "
              f"[CLAIM:{c}.cost_median], draws over budget [CLAIM:{c}.draws_over_budget] of {af.get('draws')}."
              + ("" if af.get("rule_met") is None else
                 f" The spec allows a plan to be over budget in at most {rule.get('max_share_over_budget')} of the "
                 "draws: " + ("this variant meets that rule." if af["rule_met"] else
                              "this variant does not meet that rule. It was solved within the budget planned for the "
                              "headline plan and was not re-solved with a larger reserve."))]
    for v in pv["variants"]:        # F6 S2-6: a plan given in full, evaluated as given
        if v.get("status") != "evaluated":
            continue
        c = f"variant.{v['id']}"
        bad = v.get("ineligible_units") or []
        L += ["", f"{v['id']} is evaluated as given, not solved: each unit's package from the units-table column "
              f"{v['column']}, on the same outcomes and costs as the headline plan. Its cost is [CLAIM:{c}.cost]; its cost "
              f"minus the allocatable budget is [CLAIM:{c}.budget_difference] (positive: over the budget; a plan over "
              f"the budget is reported, not refused, and its value lost can then be negative). Units given a package the signed constraints rule out: [CLAIM:{c}.ineligible]"
              + (" (" + "; ".join(f"{x['unit']}: {x['package']}" for x in bad[:GROUPS_LISTED])
                 + (" ..." if len(bad) > GROUPS_LISTED else "") + "; kept in the plan and evaluated as given)"
                 if bad else "") + "."
              + (" It breaks caps or group rules of the signed constraints (constraints_broken in the plan_variants "
                 "artifact)." if v.get("constraints_broken") else "")
              + (f" Over the uncertainty draws: {A.primary} averted [CLAIM:{c}.averted_median], cost "
                 f"[CLAIM:{c}.cost_median], draws over budget [CLAIM:{c}.draws_over_budget]." if v.get("uncertainty")
                 else f" {str(v.get('uncertainty_note') or '').capitalize()}.")]
        ss = v.get("same_spend") or {}      # review A2: equal spend, so the allocation alone differs
        L += ["", f"{v['id']} at the same spend: " + (
            f"the best plan under the signed constraints with its spending capped at {v['id']}'s cost "
            f"([CLAIM:{c}.cost]; it may spend less), solved on the same outcomes and costs, averts "
            f"[CLAIM:{c}.same_spend_gain] more {A.primary} (undiscounted) than {v['id']}"
            + (f" ([CLAIM:{c}.same_spend_gain_pct] of that plan's {A.primary} averted)"
               if ss.get("value_gain_pct") is not None else "")
            + f". The value lost above compares with the unconstrained plan at the headline budget, so it mixes a "
            f"different allocation with a different spend; this comparison holds the spending cap fixed. A plan that "
            f"breaks the signed constraints can give a negative gain here." if ss.get("status") == "solved" else
            f"no plan under the signed constraints is feasible at its cost ({ss.get('reason', 'no same-spend record')}).")]
    for v in pv["variants"]:        # Codex S1-6 r1 P3: what a group rule allows, and what each group chose
        if v.get("status") != "solved" or v.get("group_choices") is None:
            continue
        ch = v["group_choices"]
        L += ["", f"{v['id']}: one decision per {v['by']} on {', '.join(v['components'])}; "
              + ("every group must provide one of them (provide: true). " if v.get("provide") else
                 "a group may share no provision (none); to require provision, set provide: true. ")
              + f"Groups choosing none: [CLAIM:variant.{v['id']}.groups_none]. Choices: "
              + "; ".join(f"{g}: {k}" for g, k in list(ch.items())[:GROUPS_LISTED])
              + (" ..." if len(ch) > GROUPS_LISTED else "") + " (all in the plan_variants artifact)."]
    return "\n".join(L) + "\n"


def _tested_text(d: dict, t: str) -> str:
    """#248: what an outcome_ratio or burden_scale test set, in words, its numbers as claims."""
    orr = d.get("outcome_ratio") or {}
    if orr.get("values"):
        pairs = ", ".join(f"{k} → {v}" for k, v in sorted((orr.get("pairs") or {}).items()))
        held = orr.get("unpaired") or []
        return (f"Tested ratios of a package's {orr.get('outcome')} with {orr.get('component')} to the same package's "
                f"with {orr.get('reference')} in its place: "
                + ", ".join("the engine's own effect (its base adjustment removed)" if v == "engine"
                            else f"[CLAIM:dt.{t}.ratio{k}]" for k, v in enumerate(orr["values"]))
                + f" (package pairs: {pairs}"
                + (f"; held, with no counterpart: {', '.join(held)}" if held else "") + "). ")
    bsr = d.get("burden_scale") or {}
    if bsr.get("shares"):
        refs = bsr.get("references") or {}
        return ("Shares of each reference's factor (reference / model) applied: "
                + ", ".join(f"[CLAIM:dt.{t}.share{k}]" for k in range(len(bsr["shares"])))
                + "; factors: " + "; ".join(f"{rid} ({refs[rid].get('group')}): [CLAIM:dt.{t}.factor{k}]"
                                            for k, rid in enumerate(sorted(refs)))
                + ". " + (f"Assumption: {bsr['assumption']}. " if bsr.get("assumption") else ""))
    return ""


def summarize_diagnostics_point(diag_spec: dict | None, out0: dict, ids, packages, comp: str) -> dict:
    """Summarize declared `analysis.diagnostics` metrics at point values (comparator + per-package).

    Fails closed if `out0` carries diagnostics and a declared diagnostic is missing on any unit,
    and explicitly filters non-finite values before taking order statistics.
    """
    import math as _math
    if not isinstance(diag_spec, dict) or not diag_spec:
        return {}
    id_list = list(ids)
    pk_list = list(packages)
    has_by_pkg = any(out0[i].get("diag_by_pkg") for i in id_list)
    has_any_diag = has_by_pkg or any(out0[i].get("diag") for i in id_list)
    summary: dict = {}
    for n, d_cfg in diag_spec.items():
        if has_any_diag:
            missing_u = [i for i in id_list if n not in (out0[i].get("diag") or {})
                         and n not in ((out0[i].get("diag_by_pkg") or {}).get(comp) or {})]
            if missing_u:
                raise ValueError(f"analysis.diagnostics.{n}: missing on {len(missing_u)} unit(s) (e.g. {missing_u[:3]})")
        raw_c: list[float] = []
        for i in id_list:
            if n in (out0[i].get("diag") or {}):
                raw_c.append(float(out0[i]["diag"][n]))
            elif n in ((out0[i].get("diag_by_pkg") or {}).get(comp) or {}):
                raw_c.append(float(out0[i]["diag_by_pkg"][comp][n]))
        vals_c = sorted(v for v in raw_c if _math.isfinite(v))
        n_nonfin_c = len(raw_c) - len(vals_c)
        entry: dict = {
            "window": d_cfg.get("window", "cal") if isinstance(d_cfg, dict) else "cal",
            "metric": d_cfg.get("metric") if isinstance(d_cfg, dict) else None,
        }
        if vals_c:
            entry["max"] = vals_c[-1]
            entry["median"] = vals_c[len(vals_c) // 2]
        if n_nonfin_c:
            entry["n_nonfinite"] = int(n_nonfin_c)
        if has_by_pkg:
            by_pk: dict = {}
            for pk in pk_list:
                if all(pk in (out0[i].get("diag_by_pkg") or {}) and n in out0[i]["diag_by_pkg"][pk] for i in id_list):
                    raw_p = [float(out0[i]["diag_by_pkg"][pk][n]) for i in id_list]
                    vp = sorted(v for v in raw_p if _math.isfinite(v))
                    if vp:
                        pk_row = {"median": vp[len(vp) // 2], "min": vp[0], "max": vp[-1]}
                        if len(vp) < len(raw_p):
                            pk_row["n_nonfinite"] = int(len(raw_p) - len(vp))
                        by_pk[pk] = pk_row
            if by_pk:
                entry["by_package"] = by_pk
                if "median" not in entry:
                    ref_pk = comp if comp in by_pk else next(iter(by_pk))
                    entry["median"] = by_pk[ref_pk]["median"]
                    entry["max"] = by_pk[ref_pk]["max"]
        if "median" in entry or "by_package" in entry:
            summary[n] = entry
    return summary


class DiagnosticCollector:
    """Collect per-draw `analysis.diagnostics` values across packages during PSA."""

    def __init__(self, names, ids, packages, comp: str):
        self.names = list(names)
        self.ids = list(ids)
        self.pks = list(packages)
        self.comp = str(comp)
        self.samples: dict[str, dict[str, list[float]]] = {n: {} for n in self.names}

    def add(self, out, _ev=None, _cost=None) -> None:
        import math as _math
        has_by_pkg = any(out[i].get("diag_by_pkg") for i in self.ids)
        for n in self.names:
            if has_by_pkg:
                for pk in self.pks:
                    if all(pk in (out[i].get("diag_by_pkg") or {}) and n in out[i]["diag_by_pkg"][pk] for i in self.ids):
                        vp = sorted(v for v in (float(out[i]["diag_by_pkg"][pk][n]) for i in self.ids) if _math.isfinite(v))
                        if vp:
                            self.samples[n].setdefault(pk, []).append(vp[len(vp) // 2])
            elif all(n in (out[i].get("diag") or {}) for i in self.ids):
                vp = sorted(v for v in (float(out[i]["diag"][n]) for i in self.ids) if _math.isfinite(v))
                if vp:
                    self.samples[n].setdefault(self.comp, []).append(vp[len(vp) // 2])

    def summarize(self, level: float = 0.95) -> dict:
        import numpy as _np
        a = 0.5 * (1.0 - float(level))
        out_d: dict = {}
        for n, by_pk in self.samples.items():
            pk_s: dict = {}
            for pk, vals in by_pk.items():
                arr = _np.asarray([v for v in vals if _np.isfinite(v)], dtype=float)
                if arr.size:
                    pk_s[pk] = {
                        "median": float(_np.quantile(arr, 0.5)),
                        "lo": float(_np.quantile(arr, a)),
                        "hi": float(_np.quantile(arr, 1.0 - a)),
                        "n_draws": int(arr.size),
                    }
            if pk_s:
                out_d[n] = {"by_package": pk_s, "level": float(level)}
        return out_d


def diagnostic_claims(
    c_fn,
    point_art: str,
    point_prefix: str,
    uq_art: str | None,
    diags_pt: dict | None,
    diags_uq: dict | None,
    comp: str,
    *,
    uq_interval=None,
) -> list[dict]:
    """Emit claim specs (`diag.<name>.*`) for declared `analysis.diagnostics` point & PSA summaries."""
    if not isinstance(diags_pt, dict) or not diags_pt:
        return []
    diags_uq = diags_uq if isinstance(diags_uq, dict) else {}
    out: list[dict] = []
    seen: set[str] = set()

    def _push(spec_c: dict) -> None:
        cid = spec_c["id"]
        if cid not in seen:
            seen.add(cid)
            out.append(spec_c)

    has_pk = any(isinstance(v, dict) and v.get("by_package") for v in diags_pt.values())
    for dname, dv in diags_pt.items():
        if not isinstance(dv, dict):
            continue
        dc = _cid(dname)
        met = str(dv.get("metric") or "")
        psa_pk = (diags_uq.get(dname) or {}).get("by_package") or {}
        if has_pk:
            by_pk = dv.get("by_package") or ({comp: {"median": dv.get("median")}} if dv.get("median") is not None else {})
            for pk, pv_d in by_pk.items():
                pkc = _cid(pk)
                if isinstance(pv_d, dict) and pv_d.get("median") is not None:
                    pf = f"{point_prefix}.{dname}.by_package.{pk}.median" if dv.get("by_package") else f"{point_prefix}.{dname}.median"
                    _push(c_fn(f"diag.{dc}.{pkc}.median", "scalar", point_art, pf, met))
                if uq_art and isinstance(psa_pk.get(pk), dict) and psa_pk[pk].get("median") is not None:
                    uf = f"data.diagnostics.{dname}.by_package.{pk}"
                    iv_kw = {"interval": uq_interval} if uq_interval is not None else {}
                    _push(c_fn(f"diag.{dc}.{pkc}.psa_median", "scalar", uq_art, f"{uf}.median", met, **iv_kw))
                    if psa_pk[pk].get("lo") is not None:
                        _push(c_fn(f"diag.{dc}.{pkc}.psa_lo", "scalar", uq_art, f"{uf}.lo", met))
                    if psa_pk[pk].get("hi") is not None:
                        _push(c_fn(f"diag.{dc}.{pkc}.psa_hi", "scalar", uq_art, f"{uf}.hi", met))
        else:
            if dv.get("median") is not None:
                _push(c_fn(f"diag.{dc}.median", "scalar", point_art, f"{point_prefix}.{dname}.median", met))
            if dv.get("max") is not None:
                _push(c_fn(f"diag.{dc}.max", "scalar", point_art, f"{point_prefix}.{dname}.max", met))
            ps = psa_pk.get(comp) if isinstance(psa_pk, dict) else None
            if uq_art and isinstance(ps, dict) and ps.get("median") is not None:
                uf = f"data.diagnostics.{dname}.by_package.{comp}"
                iv_kw = {"interval": uq_interval} if uq_interval is not None else {}
                _push(c_fn(f"diag.{dc}.psa_median", "scalar", uq_art, f"{uf}.median", met, **iv_kw))
                if ps.get("lo") is not None:
                    _push(c_fn(f"diag.{dc}.psa_lo", "scalar", uq_art, f"{uf}.lo", met))
                if ps.get("hi") is not None:
                    _push(c_fn(f"diag.{dc}.psa_hi", "scalar", uq_art, f"{uf}.hi", met))
    return out


def diagnostics_results_lines(diags_pt: dict | None, diags_uq: dict | None, comp: str) -> list[str]:
    """Render declared `analysis.diagnostics` point + PSA table for `results.md` using `[CLAIM:...]` tokens."""
    if not isinstance(diags_pt, dict) or not diags_pt:
        return []
    diags_uq = diags_uq if isinstance(diags_uq, dict) else {}
    L = ["", "## Engine diagnostics (declared in analysis.diagnostics)", ""]
    has_pk = any(isinstance(v, dict) and v.get("by_package") for v in diags_pt.values())
    if has_pk:
        L += ["| Diagnostic | Window | Metric | Package | Point (unit median) | PSA median (UI) |",
              "|---|---|---|---|---|---|"]
        for dname, dv in diags_pt.items():
            if not isinstance(dv, dict):
                continue
            dc = _cid(dname)
            win_s = str(dv.get("window") or "cal")
            met_s = str(dv.get("metric") or "")
            by_pk = dv.get("by_package") or ({comp: {"median": dv.get("median")}} if dv.get("median") is not None else {})
            psa_pk = (diags_uq.get(dname) or {}).get("by_package") or {}
            for pk, pv_d in by_pk.items():
                pkc = _cid(pk)
                pt_txt = f"[CLAIM:diag.{dc}.{pkc}.median]" if (isinstance(pv_d, dict) and pv_d.get("median") is not None) else "n/a"
                ps = psa_pk.get(pk)
                psa_txt = f"[CLAIM:diag.{dc}.{pkc}.psa_median]" if (isinstance(ps, dict) and ps.get("median") is not None) else "n/a"
                L.append(f"| {dname} | {win_s} | {met_s} | {pk} | {pt_txt} | {psa_txt} |")
    else:
        L += ["| Diagnostic | Window | Metric | Comparator median | Comparator max | PSA median (UI) |",
              "|---|---|---|---|---|---|"]
        for dname, dv in diags_pt.items():
            if isinstance(dv, dict):
                dc = _cid(dname)
                psa_pk = (diags_uq.get(dname) or {}).get("by_package") or {}
                ps = psa_pk.get(comp) if isinstance(psa_pk, dict) else None
                med_txt = f"[CLAIM:diag.{dc}.median]" if dv.get("median") is not None else "n/a"
                max_txt = f"[CLAIM:diag.{dc}.max]" if dv.get("max") is not None else "n/a"
                psa_txt = f"[CLAIM:diag.{dc}.psa_median]" if (isinstance(ps, dict) and ps.get("median") is not None) else "n/a"
                L.append(f"| {dname} | {dv.get('window') or 'cal'} | {dv.get('metric') or ''} | "
                         f"{med_txt} | {max_txt} | {psa_txt} |")
    L.append("")
    return L


def results_template(A, point, uq, stab, sens, dts, cal, emu_acc, burden=None, anchor=None) -> str:
    o = A.primary
    s = A.spec
    L = [f"# Results: {s['question'].strip()}", "",
         "Rendered by the harness (toolkit/analysis) from its artifacts; no number below was typed by an agent.", "",
         "## Recommendation", "",
         f"The plan assigns one package to each of [CLAIM:units.total] units within "
         + (f"[CLAIM:cost.allocatable] (allocated: [CLAIM:cost.allocated]). It averts [CLAIM:headline.point] {o} "
            f"against the comparator ({s['comparator'].get('text', s.comparator)}); median over the uncertainty draws "
            f"[CLAIM:headline.median]. Units with no package: [CLAIM:units.no_package]." if not point.get("plan_rule")
            else f"[CLAIM:cost.allocatable] (allocated at the point values: [CLAIM:cost.allocated]). It is the plan with "
            f"the best expected {o} averted over the [CLAIM:uq.draws] uncertainty draws, within the budget in every "
            f"draw (deliverable.plan: expected_value)"
            + ("; at the point costs it costs more than the budget (the point costs are not a draw)"
               if (point.get("plan_rule") or {}).get("point_cost_over_budget") else "")
            + f". Over those draws it averts "
            f"[CLAIM:headline.mean] {s['deliverable']['headline']['outcome']} on average against the comparator "
            f"({s['comparator'].get('text', s.comparator)}). Median {o} averted over the draws: "
            f"[CLAIM:headline.median]; {o} averted at the point values: [CLAIM:headline.point]. The per-unit values in "
            f"the allocation file are means over the same draws. [CLAIM:plan_rule.units_differ] units differ from the "
            f"plan solved at the point values; stability, sensitivity and the decision tests below re-solve at the point "
            f"values and compare with that plan, and the budget frontier is not drawn. Units with no package: "
            f"[CLAIM:units.no_package]."), ""]
    sv = point.get("solver") or {}
    if sv.get("gap_rel") is not None:      # 1C-c (D3): what "optimal" was proven to
        L += [f"Solver: status {sv.get('status')}. The plan is proven optimal within a relative gap of "
              f"{float(sv['gap_rel']):g} of the gain over each unit's least-benefit package (optimizer.gap_rel in "
              "toolkit/analysis/thresholds.yaml).", ""]
    L += ["| Component | Units |", "|---|---|"]
    L += [f"| {c} | [CLAIM:mix.{c}] |" for c in s["options"]["components"]]
    L += ["", "| Package | Units |", "|---|---|"]
    L += [f"| {k} | {v} |" for k, v in sorted(point["packages"].items(), key=lambda kv: -kv[1])]
    fl = point.get("cost_floors") or {}
    if fl.get("items"):
        L += ["", f"Per-outcome cost increments ({', '.join(fl['items'])}) floored at zero at the point values: "
              f"[CLAIM:cost.floored_unit_packages.point] unit x package combinations. {fl['statement']}"]
        uf = uq.get("cost_floors")
        if uf:
            L += ["", "In the uncertainty draws: [CLAIM:cost.floored_unit_packages.draws_with_floors] of "
                  "[CLAIM:uq.draws] draws floored an increment, at most [CLAIM:cost.floored_unit_packages.draw_max] "
                  f"unit x package combinations in one draw. {uf['statement']}"]
    rule = point.get("rule") or []
    if rule:
        L += ["", "### Decision rule", "",
              f"Units by package, with the range of their {o} per person under the comparator over the window "
              "(the burden the package is chosen against):", "",
              "| Package | Number of units | Comparator per person (min to max) | Units |", "|---|---|---|---|"]
        L += [f"| {r['package']} | {r['n_units']} | {_fmt(r['burden_min'])} to {_fmt(r['burden_max'])} | "
              f"{', '.join(r['units'][:12])}{' ...' if len(r['units']) > 12 else ''} |" for r in rule]
    for oc in A.outcomes[1:]:
        L += ["", f"Also averted: [CLAIM:averted.{oc}.point] {oc} (median [CLAIM:averted.{oc}.median])."]
    from toolkit.spec import engine_parameters as PV
    sv = PV.markdown(_spec_rows(A), ref=lambda n, k: f"[CLAIM:spec_value.{n}.{k}]" if _claimable(n) else None)
    if sv:
        L += [""] + sv[:-1]
    L += ["", "## Uncertainty: what the interval covers", "",
          f"Interval over [CLAIM:uq.draws] draws: **{uq['label']}**.", ""]
    for e in uq["excludes"]:
        L.append(f"- Not covered: {e['kind']}: {e['reason']}")
    L += ["", f"[CLAIM:uq.units_stable_90] units keep their package in at least 90% of re-optimised draws.", ""]
    inter = point.get("interactions") or []
    if inter:
        L += ["## Component interactions (computed from the point outcomes)", "",
              f"Interaction ratio = ({o} with both / comparator) / (({o} with the first / comparator) x ({o} with the "
              "second / comparator)), over all units. 1 means the two combine multiplicatively; above 1, the pair "
              "averts less than the product of the single effects (overlap); below 1, more.", "",
              "| Components | Ratio with first | Ratio with second | Ratio with both | Interaction ratio |",
              "|---|---|---|---|---|"]
        L += [f"| {r['a']} + {r['b']} | {_fmt(r['ratio_a'])} | {_fmt(r['ratio_b'])} | {_fmt(r['ratio_ab'])} | "
              f"{_fmt(r['interaction_ratio'])} |" for r in inter]
        L.append("")
    L += ["## Calibration", ""]
    if cal.get("method") == "emulator_inversion":
        d = cal["diagnostics"]
        L += [f"Emulator inversion per unit; [CLAIM:calibration.clamped] of {d['units']} units clamped at the range "
              f"{d['range']}; identifiability: {cal['identifiability']['status']}.", ""]
    elif cal.get("method") == "posterior":
        d, idf = cal["diagnostics"], cal.get("identifiability") or {}
        L += [f"Posterior over {d['n_targets']} targets and {d['n_parameters']} parameters (declared priors, "
              f"{d.get('observation')} observations, sampler {d.get('sampler')}); "
              + (("the point values are the posterior mode, and the plan is solved over the uncertainty draws, which "
                  + ("include the posterior draws" if "calibration" in (uq.get("covers") or []) else
                     "hold the calibration at the mode") + " (deliverable.plan: expected_value).")
                 if point.get("plan_rule") else "the plan uses the posterior mode."),
              "", "| Parameter | Class | Contraction |", "|---|---|---|"]
        for p in cal.get("names") or []:
            if not p.startswith("z:"):
                L.append(f"| {p} | {(idf.get('classes') or {}).get(p)} | "
                         f"{_fmt((idf.get('contraction') or {}).get(p))} |")
        L.append("")
    elif cal.get("method") == "likelihood":
        d = cal["diagnostics"]
        obs_lbl = d.get("observation")
        lik_hdr = "Poisson quasi-likelihood" if (not obs_lbl or obs_lbl == "poisson") else f"Composite likelihood ({obs_lbl})"
        L += [f"{lik_hdr} over {d['n_targets']} targets and {d['n_parameters']} parameters; dispersion "
              f"[CLAIM:calibration.dispersion]; converged: {d['converged']}; parameters at a bound: "
              f"{d['at_bound'] or 'none'}.", "", "| Parameter | Estimate | SE | Identifiability |", "|---|---|---|---|"]
        for p, v in (cal["identifiability"].get("parameters") or {}).items():
            L.append(f"| {p} | {_fmt(v['estimate'])} | {_fmt(v['se'])} | {v['status']} |")
        L.append("")
    L += attribute_simplifications(A)
    from toolkit.engines import benchmark_coverage as BC
    L += BC.results_lines(A.spec.raw, getattr(A.spec, "base", None))                  # the signed engine departures, as declared limitations
    if emu_acc and not emu_acc.get("direct"):
        acc = {k: v for k, v in emu_acc.items() if k != "boundary_ranking"}
        L += [f"Emulator held-out accuracy: {', '.join(f'{k} {_fmt(v)}' for k, v in acc.items())}.", ""]
        bd = emu_acc.get("boundary_ranking")      # F6 S2-4b (toolkit/analysis/boundary.py)
        if bd:
            L += [("Ranking near package switches: not judged (no unit has a runner-up package)." if not bd["units"] else
                   f"Ranking near package switches: for {bd['matched']} of {bd['units']} units closest to switching, the "
                   f"emulator orders the plan package and its runner-up as engine runs at the calibrated values do "
                   f"(threshold {bd['threshold']:.0%})."), ""]
    if burden or anchor:
        from toolkit.analysis import burden as BV
        L += (BV.anchor_results_lines(anchor) if anchor else []) + (BV.results_lines(burden) if burden else [])
    diags_pt = point.get("diagnostics") or {}
    if diags_pt:
        diags_uq = (uq.get("diagnostics") or {}) if isinstance(uq, dict) else {}
        L += diagnostics_results_lines(diags_pt, diags_uq, A.comp)
    L += ["## Allocation stability", ""]
    if stab.get("folds"):
        L += [f"{stab['method']}, {stab['n_folds']} folds. Objective lost when a group's data are withheld (worst "
              f"fold, fold plan judged with the full calibration): [CLAIM:stability.value_lost_worst] "
              f"([CLAIM:stability.value_verdict]). Package identity: mean concordance "
              f"[CLAIM:stability.concordance_mean], verdict [CLAIM:stability.identity_verdict]"
              + (" (worst-fold rank r [CLAIM:stability.rank_worst])." if stab['metrics'].get('rank_correlation_worst_fold')
                 is not None else "."), ""]
        L += [f"Across folds, up to [CLAIM:stability.dollars_worst] moves between components and up to "
              f"[CLAIM:stability.population_worst] people live in units whose package changes"
              + ("; keeping the point plan under a fold's calibration loses up to [CLAIM:stability.regret_worst] of "
                 "that fold's re-optimised objective." if stab["metrics"].get("regret_pct_worst_fold") is not None else "."), ""]
        if stab.get("components"):
            L += ["Held-out units, component by component, against the point plan: stable provision (the component "
                  "in both plans) [CLAIM:stability.stable_provision], stable absence (in neither) "
                  "[CLAIM:stability.stable_absence], changed [CLAIM:stability.changed].", ""]
    else:
        L += [f"Not run: {stab.get('reason', '')}", ""]
    L += ["## Sensitivity (one at a time)", "", "| Input | Range basis | Low end | High end | Objective swing (% of point) "
          "| Units changing package (max) | Regret (max, % of objective) | Dollars moved between components (max) "
          "| Population changing (max) | Changes the plan on |", "|---|---|---|---|---|---|---|---|---|---|"]
    for r in sens["rows"]:
        e2 = (r["low"], r["high"])
        rg = [e["regret_share"] for e in e2 if e.get("regret_share") is not None]
        trig = [k for k in ("infeasible", "share", "regret", "dollars") if any(k in (e.get("triggered_by") or []) for e in e2)]
        L.append(f"| {r['name']} | {r['basis']} | {_fmt(r['low']['value'])} | {_fmt(r['high']['value'])} | "
                 f"{_fmt(r['swing_pct_of_point'])} | "
                 f"{max(r['low']['share_units_changed'], r['high']['share_units_changed']):.0%} | "
                 f"{f'{max(rg):.2%}' if rg else 'n/a'} | {_fmt(max(e.get('dollars_moved') or 0.0 for e in e2))} | "
                 f"{_fmt(max(e.get('population_changed') or 0.0 for e in e2))} | {', '.join(trig) or 'none'} |")
    L += ["", "## Decision tests", ""]
    for d in dts:   # words from code, numbers from claims (Codex P1-4)
        if d.get("status") == "not_run":
            L += [f"**{d['test_id']}** ({d['question']}) {d['statement']} Verdict: [CLAIM:dt.{_cid(d['test_id'])}.verdict]. "
                  "No result file was written.", ""]
            continue
        t = _cid(d["test_id"])
        grp = d.get("units_changed_by_group") or []
        L += [f"**{d['test_id']}** ({d['question']}) {d['statement']} Verdict: [CLAIM:dt.{t}.verdict]; "
              f"largest share of units changing package [CLAIM:dt.{t}.share] (the plan changes when more "
              f"than [CLAIM:dt.{t}.threshold] of units change package, or on regret or dollars moved). "
              + ("At some tested value the point plan is not feasible under the test, so it cannot be kept. "
                 if d.get("point_plan_feasible") is False else "")
              + (f"Keeping the point plan loses up to [CLAIM:dt.{t}.regret_pct] of the re-optimised objective"
                 if d.get("regret_share") is not None else "")
              + ((" and up to" if d.get("regret_share") is not None else "Keeping the point plan loses up to")
                 + f" [CLAIM:dt.{t}.regret] {A.primary} (each at its own worst tested value); "
                 if d.get("regret") is not None else ("; " if d.get("regret_share") is not None else ""))
              + f"up to [CLAIM:dt.{t}.reallocated] is reallocated across units and components and the net change "
              f"between components is up to [CLAIM:dt.{t}.dollars] (each at its own worst tested value), and up to "
              f"[CLAIM:dt.{t}.population] people live in units whose package changes"
              + (" (at the value with the most units changing, most changes in "
                 + ", ".join(f"{g['group']}: [CLAIM:dt.{t}.group{k}]" for k, g in enumerate(grp[:GROUPS_SHOWN]))
                 + ")" if grp else "")
              + ". " + (f"Changes the plan on: {', '.join(d['triggered_by'])}. " if d.get("triggered_by") else "")
              + _tested_text(d, t)
              + f"Result file: `{d['path']}`.", ""]
    return "\n".join(L) + "\n"
