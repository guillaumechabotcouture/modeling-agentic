#!/usr/bin/env python3
"""Entry points for the stage machine (workstream C, agents/analysis_backend.py).

    validate(spec, base=None) -> list[str]           fail closed (toolkit/spec/schema.py)
    pipeline_steps(spec_path, run_dir) -> list[dict] steps for models/pipeline.yaml (S1 runner)
    headline(run_dir) -> dict[str, float]            numbers the impact ledger records before/after a fix
    gate_findings(run_dir) -> list[dict]             contract checks, common finding shape, then one
                                                     decision-bearing finding per decision test whose
                                                     verdict changes the plan

    python3 toolkit/analysis/api.py --self-test
"""
from __future__ import annotations

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
from toolkit.analysis import contract  # noqa: E402
from toolkit.analysis.artifacts import read  # noqa: E402
from toolkit.spec import schema  # noqa: E402


# The schema reads `engine: auto` (the engine chosen after sign-off, in engine_choice.json written by the harness).
ENGINE_AUTO = True


def engine_needs(spec: dict) -> dict:
    """What an engine must offer to run this spec (for the stage machine's eligibility filter): engine component values,
    per-capita outputs, cost drivers, window metrics, unit attributes and age groups."""
    from toolkit.spec import estimates as ES
    if ES.is_estimates(spec):          # no allocation units: the outputs' window metrics and the bound attributes
        return ES.needs(spec)
    comps = {}
    for m in ((spec.get("options") or {}).get("engine_map") or {}).values():
        for k, v in (m or {}).items():
            comps.setdefault(k, [])
            if v not in comps[k]:
                comps[k].append(v)
    cal, an = spec.get("calibration") or {}, spec.get("analysis") or {}
    outs = [(spec.get("objective") or {}).get("outcome")] + list(spec.get("outcomes_reported") or [])
    if cal.get("method") in ("likelihood", "posterior"):
        t_cal = cal.get("targets") or {}
        oc_t = t_cal.get("outcome")
        if t_cal.get("kind") != "observations" and not t_cal.get("outcome_column") and not t_cal.get("outcome_col"):
            if isinstance(oc_t, str) and oc_t.startswith("windows."):
                parts_w = oc_t.split(".")
                if len(parts_w) == 3 and parts_w[2]:
                    wins.append(parts_w[2])
            elif oc_t and str(oc_t).strip() != "outcome":
                outs.append(oc_t)
            elif not oc_t:
                outs.append((spec.get("objective") or {}).get("outcome"))
    wins = ([cal["metric"]] if cal.get("method") == "emulator_inversion" and cal.get("metric") else []) + \
        [d.get("metric") for d in (an.get("diagnostics") or {}).values()]
    du = spec.get("decision_units") or {}
    attrs = list((du.get("engine_attributes") or {}).keys()) + ([cal["attribute"]] if cal.get("attribute") else [])
    ages = []
    for pm in (du.get("populations") or {}).values():
        ages += [g for g in (pm or {}).get("age_groups") or [] if g not in ages]
    uniq = lambda xs: [x for i, x in enumerate(xs) if x and x not in xs[:i]]  # noqa: E731
    return {"components": comps, "outputs": uniq(outs),
            "cost_drivers": uniq([(m or {}).get("cost_driver") for m in (an.get("cost_outputs") or {}).values()]),
            "windows": uniq(wins), "unit_attributes": uniq(attrs), "age_groups": ages}


def validate(spec, base: str | None = None) -> list[str]:
    if isinstance(spec, str):
        return schema.validate(schema.load(spec))
    return schema.validate(spec, base)


def pipeline_steps(spec_path: str, run_dir: str) -> list[dict]:
    """One step: the analysis reads the spec and its data and writes analysis/ and the deliverables. The engine
    batch inside it is resumable (scripts/compute.py keeps rows per input), so a rerun after a spec edit only
    computes what changed in the batch; the steps after it are cheap. On a cluster the step's soft deadline
    (`timeout_s`, warned about; scripts/pipeline.py kills only at its backstop, 3x it or 24 h) comes from the run's
    compute cap (scripts/compute.py `step_wall_s`); without one the runner's default applies. An unreadable compute
    budget raises ValueError."""
    if os.path.join(ROOT, "scripts") not in sys.path:
        sys.path.insert(0, os.path.join(ROOT, "scripts"))
    import compute
    wall = compute.step_wall_s()
    spec = schema.load(spec_path)
    deps = [os.path.relpath(spec_path, run_dir), os.path.relpath(spec.resolve(spec["decision_units"]["csv"]), run_dir)]
    if spec.settings_path:
        deps.append(os.path.relpath(spec.settings_path, run_dir))
    if spec.engine_auto or spec.engine_build:
        deps.append(schema.ENGINE_CHOICE)
    if spec.engine_build:
        adm_rel = "engine_build/admission.json"
        if os.path.exists(os.path.join(run_dir, adm_rel)):
            deps.append(adm_rel)
            try:
                import json as _json
                adm_doc = _json.load(open(os.path.join(run_dir, adm_rel), encoding="utf-8"))
                snap = adm_doc.get("snapshot_sha256") if isinstance(adm_doc, dict) else None
                snap_rel = f"engine_build/snapshots/{snap}.json" if isinstance(snap, str) else None
                if snap_rel and os.path.exists(os.path.join(run_dir, snap_rel)):
                    deps.append(snap_rel)
            except (OSError, ValueError):
                pass
    if spec["calibration"].get("method") in ("likelihood", "posterior"):
        deps.append(os.path.relpath(spec.resolve(spec["calibration"]["targets"]["csv"]), run_dir))
    gi = ((spec.raw.get("dynamics") or {}).get("generation_interval") or {}).get("csv")
    if gi:                                  # an estimates spec's cited generation interval (Codex r1-9)
        deps.append(os.path.relpath(spec.resolve(gi), run_dir))
    lt_p = ((spec.raw.get("cost_effectiveness") or {}).get("health_measure") or {}).get("life_table")
    lt_csv = lt_p.get("csv") if isinstance(lt_p, dict) else (lt_p if isinstance(lt_p, str) else None)
    if isinstance(lt_csv, str) and lt_csv:
        deps.append(os.path.relpath(spec.resolve(lt_csv), run_dir))
    # uncertainty_report.yaml and models/claims_ledger.yaml are written too, but S1 reserves them for their
    # registered producers (agents/enforcement.py); the manifest (and the contract checks) track them instead.
    from toolkit.spec import cea as CEASPEC, estimates as ES
    no_alloc = ES.is_estimates(spec.raw) or CEASPEC.is_cea(spec.raw)
    outs = ["analysis/manifest.json"] + ([] if no_alloc else [spec["deliverable"]["allocation_file"]]) \
        + ["results.md"]
    step = {"id": "analyze", "cmd": f"{sys.executable} {os.path.join(ROOT, 'toolkit', 'analysis', 'run.py')} {run_dir} "
                                    f"--spec {os.path.relpath(spec_path, run_dir)}",
            "inputs": deps, "outputs": outs, "produced_by": "harness"}
    if wall is not None:
        step["timeout_s"] = round(wall)
    return [step]


def headline(run_dir: str) -> dict:
    if os.path.exists(os.path.join(run_dir, "analysis", "estimates.yaml")) and not os.path.exists(
            os.path.join(run_dir, "analysis", "point.yaml")):
        from toolkit.analysis import estimates as ES       # an estimates deliverable: its outputs
        return ES.headline(run_dir)
    if os.path.exists(os.path.join(run_dir, "analysis", "cost_effectiveness.yaml")) and not os.path.exists(
            os.path.join(run_dir, "analysis", "point.yaml")):
        from toolkit.analysis import cea as CEA            # a standalone cost_effectiveness deliverable
        return CEA.headline(run_dir)
    p = read(run_dir, "analysis/point.yaml")["data"]
    u = read(run_dir, "analysis/uncertainty.yaml")["data"]
    o = next(iter(p["averted"]))
    out = {f"point_averted_{k}": float(v) for k, v in p["averted"].items()}
    fp = u["fixed_plan"][o]
    out.update({f"fixed_plan_{o}_lo": fp["ci_low"], f"fixed_plan_{o}_hi": fp["ci_high"],
                "cost_allocated": float(p["cost_allocated"])})
    af = u.get("affordability") or {}
    if af.get("draws"):        # F6 S1-1: the fixed plan's cost across the draws
        out.update({"fixed_plan_share_over_budget": float(af["share_over_budget"]),
                    "fixed_plan_cost_median": float(af["fixed_plan_cost"]["median"]),
                    "fixed_plan_cost_hi": float(af["fixed_plan_cost"]["ci_high"])})
    rv = p.get("reserve") or {}
    if rv:                     # F6 S1-1b: the reserve that makes the plan meet the affordability rule
        out.update({"reserve_fraction": float(rv["fraction"]), "reserve_usd": float(rv["reserve_usd"]),
                    "value_given_up": float(rv["value_given_up"]),
                    "value_given_up_pct": None if rv["value_given_up_pct"] is None else float(rv["value_given_up_pct"])})
    try:
        s = read(run_dir, "analysis/stability.yaml")["data"]
        if s["metrics"].get("total_benefit_loss_pct_worst_fold") is not None:
            out["stability_value_lost_pct_worst"] = float(s["metrics"]["total_benefit_loss_pct_worst_fold"])
    except OSError:
        pass
    return out


def gate_findings(run_dir: str) -> list[dict]:
    """The contract checks, then `decision_test_changes_plan` for every decision test whose verdict changes the plan
    (lead-gaps α): the stage machine's owner rule (#316) takes them to the owner, or under --signoff lead answers them
    provisionally and flags them above the report's draft. Then `decision_test_not_run` for every declared decision
    test that did not run (hb3 fix 4), declarable with the harness's reason."""
    base = contract.gate_findings(run_dir)
    dt = contract.decision_test_findings(run_dir, not_run=True)      # one read of the artifact (Codex r1 of #375)
    if any(f.get("kind") in ("analysis_contract_missing", "analysis_contract_incomplete", "analysis_contract_blocked")
           for f in base):      # the contract already says there is no completed analysis: not said twice
        dt = [f for f in dt if contract.NO_MANIFEST not in str(f.get("claim"))]
    return base + dt


def _self_test() -> int:
    import tempfile
    fails = []

    def ok(c, m):
        print(("PASS " if c else "FAIL ") + m)
        if not c:
            fails.append(m)
    with tempfile.TemporaryDirectory() as d:
        p = schema.toy_spec(d)
        ok(validate(p) == [] and validate({"schema_version": 1}, d), "AP1 validate: a path or a mapping, fail closed")
        st = pipeline_steps(p, d)
        ok(st and st[0]["outputs"][0] == "analysis/manifest.json" and "decision_spec.yaml" in st[0]["inputs"],
           f"AP2 pipeline steps name their inputs and outputs: {st}")
        ok(st[0]["cmd"].startswith(sys.executable + " "), f"AP7 the step runs with the harness interpreter: {st[0]['cmd'][:60]}")
        ok(gate_findings(d) and gate_findings(d)[0]["kind"] == "analysis_contract_missing",
           "AP3 gate_findings before the analysis ran: missing (fail closed)")
        # AP9 (lead-gaps α): the backend's findings carry the decision-bearing ones the contract module reads
        _dtf = contract.decision_test_findings
        try:
            contract.decision_test_findings = lambda rd, **k: [{"kind": "decision_test_changes_plan", "key": "DT1"}]
            got = [f["kind"] for f in gate_findings(d)]
        finally:
            contract.decision_test_findings = _dtf
        ok(got[0] == "analysis_contract_missing" and got[-1] == "decision_test_changes_plan",
           f"AP9 gate_findings adds every plan-changing decision test after the contract checks: {got}")
        # AP9b (hb3 fix 4): and every declared decision test that did not run, after those
        # from the same read as the plan-changing ones (Codex r1 of #375, P1-2: a rerun between two reads lost it)
        try:
            contract.decision_test_findings = lambda rd, **k: [{"kind": "decision_test_changes_plan", "key": "DT1"}] + (
                [{"kind": "decision_test_not_run", "key": "DT2"}] if k.get("not_run") is True else [])
            got_nr = [f["kind"] for f in gate_findings(d)]
        finally:
            contract.decision_test_findings = _dtf
        ok(got_nr[0] == "analysis_contract_missing" and got_nr[-1] == "decision_test_not_run",
           f"AP9b gate_findings adds every declared decision test that did not run, from the same read: {got_nr}")
        got = [f["kind"] for f in gate_findings(d)]
        ok(got.count("analysis_contract_missing") == 1 and "analysis_contract_decision_test" not in got,
           f"AP10 before the analysis ran the missing manifest is reported once, by the contract checks: {got}")
        try:
            need = engine_needs(schema.load(p).raw)
            ok(need["components"] == {"a": [1], "b": [1]} and "dalys" in need["outputs"] and "cases" in need["outputs"]
               and need["windows"] == ["prev"] and "x" in need["unit_attributes"],
               f"AP4 engine_needs states what an engine must offer for this spec: {need}")
        except Exception as e:  # noqa: BLE001
            ok(False, f"AP4 engine_needs: {type(e).__name__}: {e}")
        ok(globals().get("ENGINE_AUTO") is True, "AP5 the API declares engine: auto support")
        import json
        import yaml
        raw = yaml.safe_load(open(p))
        raw["engine"] = {"auto": True}
        yaml.safe_dump(raw, open(p, "w"))
        json.dump({"engine": {"ref": "toolkit.engines.contract:ToyEngine"}, "why": "w"},
                  open(os.path.join(d, "engine_choice.json"), "w"))
        try:
            st = pipeline_steps(p, d)
            ok("engine_choice.json" in st[0]["inputs"], f"AP6 the engine choice is an input of the analyze step: {st}")
        except Exception as e:  # noqa: BLE001
            ok(False, f"AP6 the engine choice is an input of the analyze step: {type(e).__name__}: {e}")
        # AP8 (Nigeria v2 full run, 2026-11-02): the analyze step was killed by the runner's fixed 1-h limit with
        # 184 of 256 design points done. Its limit now follows the run's compute cap on the cluster's target pool.
        keys = ("MA_COMPUTE_SCHEDULER", "MA_COMPUTE_RESOURCE", "MA_COMPUTE_TARGET_WORKERS", "MA_COMPUTE_PROCS_PER_WORKER",
                "MA_COMPUTE_CORES_PER_WORKER", "MA_COMPUTE_MAX_CORE_HOURS")
        saved = {k: os.environ.pop(k) for k in keys if k in os.environ}
        try:
            st = pipeline_steps(p, d)
            ok("timeout_s" not in st[0], f"AP8a without a cluster the runner's default limit applies: {st[0].get('timeout_s')}")
            os.environ.update(MA_COMPUTE_RESOURCE="compute", MA_COMPUTE_TARGET_WORKERS="8", MA_COMPUTE_MAX_CORE_HOURS="150")
            st = pipeline_steps(p, d)
            # 150 core-hours on 8 workers x 8 cores: 8437.5 s; twice that, plus the hour the step had before.
            ok(st[0].get("timeout_s") == 20475, f"AP8b the limit comes from the declared compute cap: {st[0].get('timeout_s')}")
            os.environ["MA_COMPUTE_MAX_CORE_HOURS"] = "100000"
            ok(pipeline_steps(p, d)[0].get("timeout_s") == 24 * 3600, "AP8c the limit has a ceiling (24 h)")
            for k, bad in (("MA_COMPUTE_MAX_CORE_HOURS", "lots"), ("MA_COMPUTE_TARGET_WORKERS", "eight"),
                           ("MA_COMPUTE_MAX_CORE_HOURS", "nan")):
                os.environ.update(MA_COMPUTE_MAX_CORE_HOURS="150", MA_COMPUTE_TARGET_WORKERS="8")
                os.environ[k] = bad
                try:
                    pipeline_steps(p, d)
                    ok(False, f"AP8d an unreadable {k}={bad!r} is refused (fail closed)")
                except ValueError:
                    ok(True, f"AP8d an unreadable {k}={bad!r} is refused (fail closed)")
        except Exception as e:  # noqa: BLE001
            ok(False, f"AP8 the analyze step's limit from the compute budget: {type(e).__name__}: {e}")
        finally:
            for k in keys:
                os.environ.pop(k, None)
            os.environ.update(saved)
    if fails:
        print(f"FAILED: {len(fails)} case(s)")
        return 1
    print("OK: all self-test cases passed.")
    return 0


if __name__ == "__main__":
    sys.exit(_self_test() if sys.argv[1:2] == ["--self-test"] else (print(__doc__) or 2))
