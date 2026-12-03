#!/usr/bin/env python3
"""Permanent $0 pre-flight checker for v2 runs (environment probe + combinatorial StubTasks matrix).

    python3 scripts/preflight.py                    # Layer 1 (env) + Layer 2 (matrix)
    python3 scripts/preflight.py --env-only         # ~2s environment, sandbox, allowlist & prompt probe
    python3 scripts/preflight.py --matrix-only      # ~10-15s $0 combinatorial StubTasks regression matrix
    python3 scripts/preflight.py --require-sandbox  # fail closed if bwrap sandbox is unavailable
    python3 scripts/preflight.py --json             # machine-readable JSON summary
    python3 scripts/preflight.py --self-test        # CI self-test

Exercises the high-risk cross-stage boundaries before launching paid benchmark or production runs:
  Layer 1 (env): runtime imports, allowlist YAML schema, derivation & engine bwrap sandboxes, prompt formatting.
  Layer 2 (matrix, $0, zero LLM/network calls):
    - spec validation MCP (`validate_spec_draft` returns ok=False without NameError, ok=True on valid spec,
      and preserves `run_state.json`)
    - deliverable kinds: `package_per_unit`, standalone `cost_effectiveness`, and `estimates`
    - built-engine pre-sign coverage (`built:` prefix enforcement, partial multi-value coverage, valid departure)
    - built-engine A8 Try-1 out-of-band -> Try-2 pass retry loop + `trials: []` signed departure
    - built-engine A6 edges (compound modifier component, zero-default switch via decision_test, threshold
      parameter on real `ref_units`, plus dead-parameter rejection)
    - ACQUIRE -> EVIDENCE -> derivation loop (`short_id` resolution, coded `_views` without prose leaks,
      literature JSON read policy, and `SystemExit` line preservation with prose stripping)

Strictly disease-agnostic: nothing here names a disease, place, or specific intervention.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import re
import string
import sys
import tempfile
import time
from dataclasses import asdict, dataclass

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
for _p in (REPO, HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from lib import safe_io as SIO  # noqa: E402


@dataclass
class CheckResult:
    name: str
    layer: str
    status: str  # "pass" | "warn" | "fail"
    elapsed_s: float
    detail: str


def _run_check(name: str, layer: str, fn) -> CheckResult:
    t0 = time.monotonic()
    try:
        status, detail = fn()
        if status not in ("pass", "warn", "fail"):
            status = "fail"
            detail = f"invalid check status {status!r}: {detail}"
    except Exception as e:  # noqa: BLE001 -- fail closed on any unhandled preflight exception
        status = "fail"
        detail = f"{type(e).__name__}: {e}"
    return CheckResult(name=name, layer=layer, status=status, elapsed_s=round(time.monotonic() - t0, 2), detail=str(detail))


# --------------------------------------------------------------------------- Layer 1: Environment probe
def _check_imports() -> tuple[str, str]:
    def _try(name: str, loader) -> str | None:
        try:
            loader()
            return None
        except Exception as e:  # noqa: BLE001
            return f"{name} ({type(e).__name__}: {e})"

    checks = [
        ("numpy", lambda: __import__("numpy")),
        ("pandas", lambda: __import__("pandas")),
        ("scipy", lambda: __import__("scipy")),
        ("yaml", lambda: __import__("yaml")),
        ("pulp", lambda: __import__("pulp")),
        ("starsim", lambda: __import__("starsim")),
        ("scripts.pipeline", lambda: __import__("scripts.pipeline")),
        ("agents.stage_machine", lambda: __import__("agents.stage_machine")),
        ("agents.v2_sdk_tasks", lambda: __import__("agents.v2_sdk_tasks")),
        ("agents.acquire", lambda: __import__("agents.acquire")),
        ("agents.analysis_backend", lambda: __import__("agents.analysis_backend")),
        ("agents.engine_build_stage", lambda: __import__("agents.engine_build_stage")),
        ("agents.report_render", lambda: __import__("agents.report_render")),
        ("toolkit.spec.schema", lambda: __import__("toolkit.spec.schema")),
        ("toolkit.spec.cea", lambda: __import__("toolkit.spec.cea")),
        ("toolkit.spec.estimates", lambda: __import__("toolkit.spec.estimates")),
        ("toolkit.analysis.api", lambda: __import__("toolkit.analysis.api")),
        ("toolkit.analysis.run", lambda: __import__("toolkit.analysis.run")),
        ("toolkit.analysis.cea", lambda: __import__("toolkit.analysis.cea")),
        ("toolkit.analysis.contract", lambda: __import__("toolkit.analysis.contract")),
        ("toolkit.engines.built.admission", lambda: __import__("toolkit.engines.built.admission")),
        ("toolkit.engines.built.worker", lambda: __import__("toolkit.engines.built.worker")),
    ]
    missing = [err for name, fn in checks if (err := _try(name, fn)) is not None]
    if missing:
        return "fail", "import errors: " + "; ".join(missing[:5])
    return "pass", f"{len(checks)} core runtime modules imported cleanly"


def _check_allowlist() -> tuple[str, str]:
    from agents import acquire as ACQ
    doc, sha = ACQ.load_allowlist()
    enabled = [s["id"] for s in doc["sources"] if s.get("status") == "enabled" and not s.get("requires_key")]
    if not enabled:
        return "fail", "allowlist has zero enabled keyless sources"
    return "pass", f"allowlist v{doc['version']} valid ({len(enabled)} enabled keyless sources, sha={sha[:12]})"


def _check_sandbox(kind_fn, label: str, require_sandbox: bool) -> tuple[str, str]:
    sk = kind_fn()
    if sk is not None:
        return "pass", f"{label} sandbox active ({sk})"
    if require_sandbox:
        return "fail", f"{label} sandbox unavailable on {sys.platform} (--require-sandbox / MA_REQUIRE_SANDBOX=1)"
    return "warn", f"{label} sandbox unavailable on {sys.platform} (ok for local macOS; Linux/Docker requires bwrap)"


def _check_prompt_templates() -> tuple[str, str]:
    from agents import v2_sdk_tasks as SDK
    stray = {}
    for k, tmpl in SDK.PROMPTS.items():
        try:
            fields = {f for _, f, _, _ in string.Formatter().parse(tmpl) if f is not None}
        except ValueError as e:
            fields = {f"<unparseable: {e}>"}
        bad = sorted(f for f in fields if not re.fullmatch(r"[a-z_]+", f))
        if bad:
            stray[k] = bad
    if stray:
        return "fail", f"prompt template stray braces: {stray}"
    ptxt = open(SDK.PRINCIPLES_FILE, encoding="utf-8").read().strip()
    missing_p = [k for k, v in SDK.PROMPTS.items() if ptxt not in v.replace("{{", "{").replace("}}", "}")]
    if missing_p:
        return "fail", f"prompts missing decision_design_principles.md: {missing_p}"
    return "pass", f"{len(SDK.PROMPTS)} prompt templates valid and carry design principles"


def check_environment(*, require_sandbox: bool = False) -> list[CheckResult]:
    import pipeline as P
    from toolkit.engines.built import worker as BWORK
    req = bool(require_sandbox or os.environ.get("MA_REQUIRE_SANDBOX") == "1")
    return [
        _run_check("env:imports", "env", _check_imports),
        _run_check("env:allowlist", "env", _check_allowlist),
        _run_check("env:derivation_sandbox", "env", lambda: _check_sandbox(P.sandbox_kind, "derivation", req)),
        _run_check("env:engine_sandbox", "env", lambda: _check_sandbox(BWORK.engine_sandbox_kind, "engine", req)),
        _run_check("env:prompt_templates", "env", _check_prompt_templates),
    ]


# --------------------------------------------------------------------------- Layer 2: Combinatorial $0 Matrix
def _case_spec_validate_mcp() -> tuple[str, str]:
    from agents import stage_machine as SM, v2_sdk_tasks as SDK
    from toolkit.spec import schema as SCH
    with tempfile.TemporaryDirectory() as td:
        d_miss = os.path.join(td, "miss")
        os.makedirs(d_miss)
        st = SM.init_run(d_miss, "Test policy question?", signoff="lead", derived_inputs=True)
        SM.save_state(d_miss, st)
        before = open(os.path.join(d_miss, SM.STATE_FILE), "rb").read()
        v_miss = SDK._run_spec_validate(d_miss, {"n": 0})
        after = open(os.path.join(d_miss, SM.STATE_FILE), "rb").read()
        if v_miss.get("ok") is not False:
            return "fail", f"expected ok=False on missing spec, got {v_miss}"
        if any("NameError" in str(p) or "validation error:" in str(p) for p in (v_miss.get("problems") or [])):
            return "fail", f"validate_spec_draft raised internal error: {v_miss.get('problems')}"
        if before != after:
            return "fail", "validate_spec_draft mutated run_state.json"

        d_ok = os.path.join(td, "ok")
        os.makedirs(d_ok)
        SCH.toy_spec(d_ok)
        st_ok = SM.init_run(d_ok, "Test policy question?", signoff="lead", derived_inputs=False)
        SM.save_state(d_ok, st_ok)
        v_ok = SDK._run_spec_validate(d_ok, {"n": 0})
        if v_ok.get("ok") is not True or v_ok.get("problems"):
            return "fail", f"expected ok=True on valid toy spec, got {v_ok}"
    return "pass", "validate_spec_draft rejects missing spec cleanly, passes valid spec, preserves run_state.json"


def _case_deliverable_allocation_e2e() -> tuple[str, str]:
    import yaml
    from agents import analysis_backend as AB, stage_machine as SM
    from agents.v2_tasks import StubTasks
    from toolkit.analysis import contract as CT
    from toolkit.spec import schema as SCH
    with tempfile.TemporaryDirectory() as td:
        p = SCH.toy_spec(td, n=10)
        raw = SCH.direct_toy(yaml.safe_load(open(p, encoding="utf-8")))
        raw["uncertainty"]["draws"] = 8
        SIO.remove_nofollow(td, "decision_spec.yaml")
        st = SM.init_run(td, "Which package per unit?", signoff="lead", derived_inputs=False)
        status = SM.Machine(td, StubTasks({"spec": raw}), st, backend=AB.backend("toolkit"),
                            log=lambda *_: None, cross_engine_check=False).run()
        gf = CT.gate_findings(td)
        rep = os.path.join(td, "report.md")
        if status not in ("completed", "completed_scope_declared") or gf or not os.path.isfile(rep):
            return "fail", f"allocation E2E status={status!r}, contract_findings={gf}, report={os.path.isfile(rep)}"
    return "pass", f"package_per_unit E2E reached {status!r} with 0 contract findings"


def _case_deliverable_cea_standalone_e2e() -> tuple[str, str]:
    from agents import analysis_backend as AB, stage_machine as SM
    from agents.v2_tasks import StubTasks
    from toolkit.analysis import contract as CT
    from toolkit.spec import cea as CEASPEC
    with tempfile.TemporaryDirectory() as td:
        raw = CEASPEC.toy_cea_spec(td, standalone=True)
        raw["uncertainty"] = {
            "draws": 8, "seed": 11,
            "sources": [{"kind": "engine_parameters"}, {"kind": "health_weights"}],
            "excluded": [
                {"kind": "calibration", "reason": "preflight test"},
                {"kind": "costs", "reason": "fixed prices"},
                {"kind": "emulator", "reason": "direct evaluation"},
                {"parameter": "synergy", "reason": "preflight test"},
            ],
        }
        raw["analysis"]["decision_tests"] = [
            {"id": "dt_eff_a", "type": "parameter_value", "parameter": "eff_a", "values": [0.1, 0.9],
             "text": "Does varying eff_a change the preferred strategy?"},
        ]
        st = SM.init_run(td, "Which strategy is cost-effective?", signoff="lead", derived_inputs=False)
        status = SM.Machine(td, StubTasks({"spec": raw, "manuscript": "Standalone CEA results rendered cleanly.\n"}),
                            st, backend=AB.backend("toolkit"), log=lambda *_: None, cross_engine_check=False).run()
        gf = CT.gate_findings(td)
        rep = os.path.join(td, "report.md")
        if status not in ("completed", "completed_scope_declared") or gf or not os.path.isfile(rep):
            return "fail", f"standalone CEA E2E status={status!r}, contract_findings={gf}, report={os.path.isfile(rep)}"
    return "pass", f"standalone cost_effectiveness E2E reached {status!r} with 0 contract findings"


def _case_deliverable_estimates_steps() -> tuple[str, str]:
    from agents import analysis_backend as AB
    from toolkit.spec import estimates as ES
    with tempfile.TemporaryDirectory() as td:
        sp_path = ES.toy_dir(td)
        b = AB.backend("toolkit")
        probs = b.pre_sign_problems(td, derived=False)
        steps = b.pipeline_steps(sp_path, td)
        if probs:
            return "fail", f"estimates pre_sign_problems failed: {probs[:3]}"
        if not steps or "allocation" in " ".join(steps[0].get("outputs") or []):
            return "fail", f"estimates pipeline_steps unexpected: {steps}"
    return "pass", f"estimates spec validated cleanly with {len(steps)} pipeline step(s)"


def _cf_preflight_build(*, include_second_val: bool = False, trial_band=(0.50, 0.75), trials=None) -> dict:
    comp_vals = [0, 1, 2] if include_second_val else [0, 1]
    tlist = [
        {
            "id": "TR1",
            "dossier": "E1",
            "component": "comp_a",
            "arms": {"ctrl": {"comp_a": 0}, "trt": {"comp_a": 1}},
            "setting": {"unit": {"N": 5000.0, "haz": 0.2}},
            "window": [0.0, 1.0],
            "estimand_type": "ratio",
            "estimand_mapping": {"num": "trt", "den": "ctrl", "value": "per_capita.cases.all"},
            "published": {"lower": float(trial_band[0]), "upper": float(trial_band[1]), "level": 0.95},
        },
    ] if trials is None else list(trials)
    return {
        "id": "pf_cf",
        "kind": "closed_form",
        "why": "Needs custom_coupled_hazard_scaling not represented on any registered card",
        "mechanisms": ["custom_coupled_hazard_scaling", "exponential_survival"],
        "request": {
            "stochastic": False,
            "per_capita_invariant_to_N": True,
            "components": {"comp_a": {"values": comp_vals, "absent": 0}},
            "unit_attributes": {
                "N": {"type": "continuous", "range": [1000.0, 10000.0]},
                "haz": {"type": "continuous", "range": [0.1, 0.5]},
            },
            "outputs": {
                "per_capita": ["cases"],
                "windows": {"w0": ["surv"]},
                "cost_drivers": ["units_delivered"],
            },
            "age_groups": ["all"],
            "parameters": [
                {"name": "eff_a", "value": 0.4, "kind": "fixed", "lo": 0.1, "hi": 0.8,
                 "units": "share", "source": "dossier:E1"},
            ],
            "attribute_binding": {"N": "required", "haz": "required"},
            "decision_inputs": {
                "comp_a": [{"kind": "parameter", "name": "eff_a", "why": "effect of comp_a"}],
            },
            "expected_effects": {
                "comp_a": {"cases": "-", "surv": "+", "units_delivered": "+"},
                "eff_a": {"cases": "-", "surv": "+"},
                "haz": {"cases": "+", "surv": "-"},
            },
            "inert": {"N": {"reason": "per-capita outcomes invariant to N"}},
            "seed_test_setting": {"unit": {"N": 5000.0, "haz": 0.25}},
            "reductions": [
                {
                    "id": "RED_SURV",
                    "oracle": "constant_hazard_survival",
                    "oracle_args": {"hazard": 0.2, "dt": 1.0},
                    "set": {"comp_a": 0, "eff_a": 0.4},
                    "unit": {"N": 5000.0, "haz": 0.2},
                    "horizon": {"start": 0.0, "stop": 1.0, "window": [0.0, 1.0], "windows": {"w0": [0.0, 1.0]}},
                    "compare": {"windows.w0.surv": {"abs": 1e-6}},
                },
            ],
            "trials": tlist,
            "reference_tolerance": {"abs": 0.02, "rel": 0.04},
        },
    }


def _cf_preflight_files(*, eff_mult: float = 1.0, tag: str = "v1") -> dict[str, bytes]:
    eng_src = (
        "import math\n"
        "from toolkit.engines.contract import EngineCard, Outcomes, ParamSpec\n"
        f"TAG = {tag!r}\n"
        f"MULT = {float(eff_mult)!r}\n"
        "class Model:\n"
        "    def describe(self):\n"
        "        return EngineCard(\n"
        "            name='built:pf_cf', version='0.1',\n"
        "            mechanisms=['custom_coupled_hazard_scaling', 'exponential_survival'],\n"
        "            components={'comp_a': [0, 1]},\n"
        "            unit_attributes={'N': 'pop', 'haz': 'hazard'},\n"
        "            outputs={'per_capita': ['cases'], 'windows': ['surv'], 'cost_drivers': ['units_delivered']},\n"
        "            age_groups=['all'], valid_ranges={'N': [1000.0, 10000.0], 'haz': [0.1, 0.5]},\n"
        "        )\n"
        "    def parameters(self):\n"
        "        return [ParamSpec('eff_a', 0.4, 'fixed', units='share', lo=0.1, hi=0.8, source='dossier:E1')]\n"
        "    def evaluate(self, params, unit, package, horizon):\n"
        "        dt = max(float(horizon.stop) - float(horizon.start), 1e-6)\n"
        "        haz = float(unit.attributes['haz'])\n"
        "        ea = float(params.get('eff_a', 0.4))\n"
        "        ca = int(package.components.get('comp_a', 0))\n"
        "        h_eff = haz * max(0.05, 1.0 - MULT * ea * ca)\n"
        "        surv = math.exp(-h_eff * dt)\n"
        "        cases = 1.0 - surv\n"
        "        return Outcomes(per_capita={'cases': {'all': cases}},\n"
        "                        windows={'w0': {'surv': surv}},\n"
        "                        cost_drivers={'units_delivered': float(ca)})\n"
    )
    card = (
        "name: built:pf_cf\nversion: '0.1'\nkind: closed_form\n"
        "mechanisms:\n  - custom_coupled_hazard_scaling\n  - exponential_survival\n"
        "components:\n  comp_a: [0, 1]\n"
        "unit_attributes:\n  N: pop\n  haz: hazard\n"
        "outputs:\n  per_capita: [cases]\n  windows: [surv]\n  cost_drivers: [units_delivered]\n"
        "age_groups: [all]\n"
        "valid_ranges:\n  N: [1000.0, 10000.0]\n  haz: [0.1, 0.5]\n"
        "benchmarks: []\nassumptions:\n  - constant hazard\nlimitations:\n  - preflight fixture\n"
    )
    return {
        "engine.py": eng_src.encode("utf-8"),
        "card.yaml": card.encode("utf-8"),
        "ENGINE_NOTES.md": f"# pf_cf {tag}\n\nConstant-hazard survival fixture.\n".encode("utf-8"),
    }


def _case_built_engine_presign_coverage() -> tuple[str, str]:
    from agents import analysis_backend as AB
    with tempfile.TemporaryDirectory() as td:
        b = _cf_preflight_build(include_second_val=True)
        base_spec = {
            "_run_dir": td,
            "engine": {"build": b},
            "options": {
                "components": {"comp_a1": {}, "comp_a2": {}},
                "packages": {"none": [], "p1": ["comp_a1"], "p2": ["comp_a2"]},
                "engine_map": {"comp_a1": {"comp_a": 1}, "comp_a2": {"comp_a": 2}},
            },
            "analysis": {
                "decision_tests": [
                    {"id": "DT_EFF", "type": "parameter_value", "parameter": "eff_a", "values": [0.1, 0.8],
                     "text": "test eff_a across full declared range"},
                ],
            },
        }
        p_uncov = AB.build_coverage_problems(base_spec)
        if not any("value(s) [2]" in p for p in p_uncov):
            return "fail", f"partial multi-value component gap missed: {p_uncov}"
        p_prefix = AB.build_coverage_problems(dict(base_spec, engine_departures=[
            {"engine": "pf_cf", "component": "comp_a", "reason": "no trial for level 2", "decision_test": "DT_EFF"},
        ]))
        if not any("built:" in p for p in p_prefix):
            return "fail", f"missing 'built:' prefix not caught: {p_prefix}"
        p_good = AB.build_coverage_problems(dict(base_spec, engine_departures=[
            {"engine": "built:pf_cf", "component": "comp_a", "reason": "no trial for level 2", "decision_test": "DT_EFF"},
        ]))
        if p_good:
            return "fail", f"valid partial-value departure rejected: {p_good}"
        # Wave 4 guard: under analysis.evaluation: emulator, a fixed non-prior departure parameter is caught pre-sign
        emu_spec = copy.deepcopy(base_spec)
        emu_spec["analysis"]["evaluation"] = "emulator"
        emu_spec["engine_departures"] = [
            {"engine": "built:pf_cf", "component": "comp_a", "reason": "no trial for level 2", "decision_test": "DT_EFF"},
        ]
        p_emu = AB.build_coverage_problems(emu_spec)
        if not any("not an emulator input" in p for p in p_emu):
            return "fail", f"non-emulator departure parameter missed at pre-sign: {p_emu}"
    return "pass", "pre-sign coverage catches partial-value gap, missing 'built:' prefix, and non-emulator departure; accepts valid departure"


def _case_built_engine_a8_retry_and_departure() -> tuple[str, str]:
    from agents import analysis_backend as AB, stage_machine as SM
    from agents.v2_tasks import StubTasks
    from toolkit.engines.built import adapter as BADAPT, admission as BADM, worker as BWORK

    dev_un = BWORK.engine_sandbox_kind() is None
    with tempfile.TemporaryDirectory() as td:
        SIO.write_nofollow(td, "units.csv", b"id,region,grp,haz,pop\n0,r0,g0,0.20,2000\n1,r1,g1,0.35,4000\n", atomic=True)
        b = _cf_preflight_build(trial_band=(0.55, 0.72))
        sp = {
            "schema_version": 1, "question": "Which package per unit?",
            "decision_maker": "programme manager", "decision_date": 2026,
            "engine": {"build": b},
            "horizon": {"start": 0, "stop": 1},
            "decision_units": {
                "csv": "units.csv", "id": "id", "region": "region",
                "populations": {"all": {"column": "pop", "age_groups": ["all"]}},
                "engine_attributes": {"N": {"column": "pop"}, "haz": {"column": "haz"}},
            },
            "options": {
                "populations": {"total": "pop"},
                "components": {"comp_a": {}},
                "packages": {"generate": True},
                "engine_map": {"comp_a": {"comp_a": 1}},
                "prices": {"base_year": "2024", "index": {"2024": 1.0}},
                "cost_items": [{"id": "ca", "component": "comp_a", "value": 1.0, "price_year": "2024",
                                "price_rule": "as_published", "basis": "per_person", "includes": ["x"]}],
            },
            "objective": {"outcome": "cases", "horizon": [0, 1], "discounting": "none"},
            "constraints": {"envelope_usd": 9000},
            "comparator": {"package": "none", "text": "no package"},
            "outcomes_reported": ["cases"],
            "calibration": {"method": "none"},
            "evidence": {"dossier": "evidence_dossier.yaml"},
            "uncertainty": {
                "sources": [{"kind": "costs", "items": {"ca": [0.8, 1.2]}}],
                "excluded": [{"kind": k, "reason": "preflight"} for k in ("engine_parameters", "calibration", "emulator")],
            },
            "analysis": {
                "evaluation": "direct",
                "stability": {"holdout_group": "grp", "covariates": ["haz"]},
                "sensitivity": {"parameters": ["eff_a"]},
                "decision_tests": [],
            },
            "deliverable": {
                "kind": "package_per_unit", "allocation_file": "allocation_optimized.csv",
                "columns": {"unit": "unit", "package": "package", "value": "cases_averted"},
                "headline": {"name": "total_cases_averted", "outcome": "cases"},
            },
        }
        ev_entry = {
            "parameter:eff_a": {
                "model_value": 0.4,
                "model_source": "dossier:E1",
                "observations": [{
                    "source": "Fixture study", "where": "Table 1", "year": 2025,
                    "sites": 1, "n": 500, "sampling_frame": "general population", "value": 0.4,
                }],
                "comparison": "matches fixture",
                "chosen": {"value": 0.4, "rule": "fixture"},
            },
        }
        calls = [0]

        def _build_retry(_rd, _pk, _eid):
            calls[0] += 1
            # Try 1: eff_mult=0.25 -> ratio ~0.91 (out of [0.55, 0.72]) -> A8 fail -> must retry Try 2!
            # Try 2: eff_mult=1.0 -> ratio ~0.62 (in [0.55, 0.72]) -> A8 pass -> ENGINE_REVIEW!
            return _cf_preflight_files(eff_mult=0.25 if calls[0] == 1 else 1.0, tag=f"t{calls[0]}")

        real_b = AB.backend("toolkit")

        class _FastBackend:
            settings_paths = getattr(real_b, "settings_paths", AB.SETTINGS_PATHS)
            pre_sign_problems = real_b.pre_sign_problems
            signoff_status = real_b.signoff_status
            sign = real_b.sign
            signed_sha = real_b.signed_sha
            choice_spec = real_b.choice_spec
            eligible_engines = staticmethod(lambda _s: [])
            validate = staticmethod(lambda _p: [])
            gate_findings = staticmethod(lambda _r: [])
            spec_violations = staticmethod(lambda _r: [])
            registry_violations = staticmethod(lambda _r: [])
            headline = staticmethod(lambda _r: {"point": 1.0})

            @staticmethod
            def pipeline_steps(_sp, _rd):
                import shlex
                code = (
                    "import json, os; os.makedirs('analysis', exist_ok=True); "
                    "open('analysis/analysis.json', 'w').write(json.dumps({'headline': {'point': 1.0}})); "
                    "open('analysis/allocation_optimized.csv', 'w').write('unit,package,cases_averted\\n0,comp_a,1.0\\n')"
                )
                return [{"id": "analyze", "run": f"{shlex.quote(sys.executable)} -c {shlex.quote(code)}",
                         "inputs": ["decision_spec.yaml", "engine_choice.json", "engine_build/admission.json"],
                         "outputs": ["analysis/analysis.json", "analysis/allocation_optimized.csv"]}]

        st = SM.init_run(td, "Which package per unit?", signoff="lead", derived_inputs=False, engine_unsandboxed=dev_un)
        tasks = StubTasks({
            "spec": sp,
            "settings": {"uncertainty": {"draws": 4, "seed": 1}},
            "evidence": ev_entry,
            "build_engine": _build_retry,
        })
        status = SM.Machine(td, tasks, st, backend=_FastBackend(), log=lambda *_: None, cross_engine_check=False).run()
        end_st = SM.load_state(td)
        edges = [(h.get("from"), h.get("to")) for h in (end_st.history or []) if h.get("from") and h.get("to")]
        want_seq = [
            ("ENGINE_BUILD", "ENGINE_ADMIT"),
            ("ENGINE_ADMIT", "ENGINE_BUILD"),
            ("ENGINE_BUILD", "ENGINE_ADMIT"),
            ("ENGINE_ADMIT", "ENGINE_REVIEW"),
            ("ENGINE_REVIEW", "ENGINE_SIGN"),
            ("ENGINE_SIGN", "ANALYZE"),
        ]
        seq_ok = any(edges[i:i + len(want_seq)] == want_seq for i in range(max(0, len(edges) - len(want_seq) + 1)))
        want_calls = 3 if dev_un else 2
        if not seq_ok or calls[0] != want_calls:
            return "fail", f"A8 retry path mismatch: calls={calls[0]} (want {want_calls}), status={status!r}, edges={edges}"
        if not (status == "completed" or (dev_un and status == "run_failed")):
            return "fail", f"unexpected status after Try-2 admission: {status!r}"
        if (end_st.engine_build or {}).get("status") != "signed":
            return "fail", f"built engine did not reach signed status: {end_st.engine_build}"

        # Also check trials=[] + signed departure passes check_a8 cleanly
        b_notrial = _cf_preflight_build(trials=[])
        sp_dep = copy.deepcopy(sp)
        sp_dep["engine"] = {"build": b_notrial}
        sp_dep["engine_departures"] = [
            {"engine": "built:pf_cf", "component": "comp_a", "reason": "no trial", "decision_test": "DT_EFF"},
        ]
        sp_dep["analysis"]["decision_tests"] = [
            {"id": "DT_EFF", "type": "parameter_value", "parameter": "eff_a", "values": [0.1, 0.8], "text": "test"},
        ]
        eng_nt = BADAPT.BuiltEngine.from_verified(_cf_preflight_files(), b_notrial, unsandboxed_ok=dev_un)
        a8_dep, *_ = BADM.check_a8(eng_nt, b_notrial, sp_dep, departures_status="provisional_lead", base_dir=td)
        if a8_dep.get("status") != "pass":
            return "fail", f"check_a8 failed on trials=[] + signed departure: {a8_dep}"
    return "pass", "A8 Try-1 out-of-band retries Try 2 and reaches ENGINE_SIGN; trials=[] + signed departure passes"


def _case_built_engine_a6_edges() -> tuple[str, str]:
    import numpy as np
    from toolkit.engines.built import adapter as BADAPT, admission as BADM, worker as BWORK

    dev_un = BWORK.engine_sandbox_kind() is None
    b = {
        "id": "pf_a6",
        "kind": "closed_form",
        "why": "Needs compound modifier, switch, and threshold logic",
        "mechanisms": ["modifier_component", "switch_parameter", "threshold_targeting"],
        "request": {
            "stochastic": False,
            "per_capita_invariant_to_N": True,
            "components": {
                "base_c": {"values": [0, 1], "absent": 0},
                "mod_c": {"values": [0, 1], "absent": 0},
            },
            "unit_attributes": {
                "N": {"type": "continuous", "range": [1000.0, 10000.0]},
                "risk": {"type": "continuous", "range": [0.05, 0.95]},
            },
            "outputs": {"per_capita": ["cases"], "windows": {}, "cost_drivers": ["units_delivered"]},
            "age_groups": ["all"],
            "parameters": [
                {"name": "eff_base", "value": 0.4, "kind": "fixed", "lo": 0.1, "hi": 0.8, "units": "share", "source": "s"},
                {"name": "switch_boost", "value": 0.0, "kind": "fixed", "lo": 0.0, "hi": 0.5, "units": "share", "source": "s"},
                {"name": "z_gated", "value": 0.5, "kind": "fixed", "lo": 0.1, "hi": 1.0, "units": "share", "source": "s"},
                {"name": "risk_thresh", "value": 0.80, "kind": "fixed", "lo": 0.2, "hi": 0.9, "units": "share", "source": "s"},
            ],
            "attribute_binding": {"N": "required", "risk": "required"},
            "decision_inputs": {"base_c": {"inputs": [], "none_reason": "test"}, "mod_c": {"inputs": [], "none_reason": "test"}},
            "expected_effects": {},
            "inert": {"N": {"reason": "per-capita invariant"}},
            "seed_test_setting": {"unit": {"N": 5000.0, "risk": 0.5}},
            "reductions": [],
            "trials": [],
            "reference_tolerance": {"abs": 0.02, "rel": 0.04},
        },
    }

    def _mk_files(*, dead_switch: bool = False) -> dict[str, bytes]:
        sw_expr = "0.0" if dead_switch else "float(params.get('switch_boost', 0.0))"
        src = (
            "from toolkit.engines.contract import EngineCard, Outcomes, ParamSpec\n"
            "class Model:\n"
            "    def describe(self):\n"
            "        return EngineCard(\n"
            "            name='built:pf_a6', version='0.1',\n"
            "            mechanisms=['modifier_component', 'switch_parameter', 'threshold_targeting'],\n"
            "            components={'base_c': [0, 1], 'mod_c': [0, 1]},\n"
            "            unit_attributes={'N': 'pop', 'risk': 'risk'},\n"
            "            outputs={'per_capita': ['cases'], 'windows': [], 'cost_drivers': ['units_delivered']},\n"
            "            age_groups=['all'], valid_ranges={'N': [1000.0, 10000.0], 'risk': [0.05, 0.95]},\n"
            "        )\n"
            "    def parameters(self):\n"
            "        return [\n"
            "            ParamSpec('eff_base', 0.4, 'fixed', units='share', lo=0.1, hi=0.8, source='s'),\n"
            "            ParamSpec('switch_boost', 0.0, 'fixed', units='share', lo=0.0, hi=0.5, source='s'),\n"
            "            ParamSpec('z_gated', 0.5, 'fixed', units='share', lo=0.1, hi=1.0, source='s'),\n"
            "            ParamSpec('risk_thresh', 0.80, 'fixed', units='share', lo=0.2, hi=0.9, source='s'),\n"
            "        ]\n"
            "    def evaluate(self, params, unit, package, horizon):\n"
            "        risk = float(unit.attributes['risk'])\n"
            "        bc = int(package.components.get('base_c', 0))\n"
            "        mc = int(package.components.get('mod_c', 0))\n"
            "        eb = float(params.get('eff_base', 0.4))\n"
            f"        sw = {sw_expr}\n"
            "        zg = float(params.get('z_gated', 0.5))\n"
            "        rt = float(params.get('risk_thresh', 0.80))\n"
            "        active = bc and (not mc or risk >= rt)\n"
            "        eff = min(0.95, eb + 0.25 * sw * zg) if active else 0.0\n"
            "        cases = risk * (1.0 - eff)\n"
            "        return Outcomes(per_capita={'cases': {'all': cases}}, windows={},\n"
            "                        cost_drivers={'units_delivered': 1.0 if active else 0.0})\n"
        )
        return {"engine.py": src.encode("utf-8"), "card.yaml": b"name: built:pf_a6\n", "ENGINE_NOTES.md": b"# pf_a6\n"}

    spec = {
        "engine": {"build": b},
        "objective": {"horizon": [0.0, 1.0]},
        "options": {
            "components": {"base_c": {}, "mod_c": {}},
            "engine_map": {"base_c": {"base_c": 1}, "mod_c": {"mod_c": 1}},
            "packages": {"none": [], "base_only": ["base_c"], "base_mod": ["base_c", "mod_c"]},
        },
        "analysis": {
            "decision_tests": [
                {"id": f"dt_pad_{i}", "type": "parameter_value", "parameter": "eff_base", "values": [0.2 + 0.02 * i], "text": "pad"}
                for i in range(12)
            ],
        },
    }
    from toolkit.engines.contract import UnitSpec
    ref_units = [UnitSpec("u1", {"N": 5000.0, "risk": 0.15}), UnitSpec("u2", {"N": 5000.0, "risk": 0.55}),
                 UnitSpec("u3", {"N": 5000.0, "risk": 0.88})]
    th = BADM.load_thresholds()
    eng_ok = BADAPT.BuiltEngine.from_verified(_mk_files(dead_switch=False), b, unsandboxed_ok=dev_un)
    r_ok = BADM.check_a6(eng_ok, b, spec, np.random.default_rng(7), n_bases=3, min_moving=2, th=th, ref_units=ref_units)
    if r_ok.get("status") != "pass":
        return "fail", f"healthy modifier/switch/threshold engine failed A6: {r_ok.get('problems')}"
    eng_dead = BADAPT.BuiltEngine.from_verified(_mk_files(dead_switch=True), b, unsandboxed_ok=dev_un)
    r_dead = BADM.check_a6(eng_dead, b, spec, np.random.default_rng(7), n_bases=3, min_moving=2, th=th, ref_units=ref_units)
    if r_dead.get("status") != "fail" or not any("switch_boost" in str(p) for p in (r_dead.get("problems") or [])):
        return "fail", f"dead switch_boost was not caught by A6: {r_dead}"
    return "pass", "A6 passes compound modifier + zero-default switch + threshold ref_units, and rejects dead parameter"


def _case_acquire_views_evidence_and_derivation() -> tuple[str, str]:
    import yaml
    import pipeline as P
    from agents import acquire as ACQ, v2_sdk_tasks as SDK

    marker = "PREFLIGHT_UNTRUSTED_91827"
    with tempfile.TemporaryDirectory() as td:
        csv_body = f"unit,val\nu1,{marker}\n".encode("utf-8")
        ct_body = json.dumps({
            "studies": [{
                "protocolSection": {
                    "identificationModule": {"nctId": "NCT01234567", "briefTitle": f"Prose {marker}"},
                    "armsInterventionsModule": {"armGroups": [{"label": "A"}, {"label": "B"}]},
                },
                "hasResults": True,
                "resultsSection": {"outcomeMeasuresModule": {"outcomeMeasures": [{"title": marker}]}},
            }],
        }).encode("utf-8")
        xml_body = (
            f"<PubmedArticleSet><PubmedArticle><MedlineCitation><PMID>12345678</PMID>"
            f"<Article><ArticleTitle>{marker}</ArticleTitle>"
            f"<Journal><JournalIssue><PubDate><Year>2024</Year></PubDate></JournalIssue></Journal>"
            f"</Article></MedlineCitation><PubmedData><ArticleIdList>"
            f"<ArticleId IdType='doi'>10.1000/pf.001</ArticleId></ArticleIdList></PubmedData>"
            f"</PubmedArticle></PubmedArticleSet>"
        ).encode("utf-8")
        routes = {
            "/api/csv": (200, "text/csv", csv_body, {}),
            "/api/ctgov": (200, "application/json", ct_body, {}),
            "/api/pubmed": (200, "application/xml", xml_body, {}),
            "/api/pubmed?drop_tag=UNKEPT+QUERY+9911": (200, "application/xml", xml_body, {}),
        }
        with ACQ.AcquireFixtureServer(routes) as srv:
            al_doc = {
                "version": 1,
                "wanted_kinds": ["population", "trial_effect", "context"],
                "accepted_licences": ["CC-BY-4.0"],
                "sources": [
                    {
                        "id": "svc_tab", "holds": "tabular fixture", "status": "enabled", "requires_key": False,
                        "rate_limit": {"rps": 50},
                        "licence": {"id": "CC-BY-4.0", "terms_url": "https://example.org/l", "checked": "2026-01-01",
                                    "redistribution": "allowed"},
                        "endpoints": {"ep": {"host": "127.0.0.1", "path_template": "/api/csv",
                                             "allowed_content_types": ["text/csv"], "wanted_kinds": ["population"], "params": {}}},
                    },
                    {
                        "id": "ctgov", "holds": "trial fixture", "status": "enabled", "requires_key": False,
                        "rate_limit": {"rps": 50},
                        "licence": {"id": "CC-BY-4.0", "terms_url": "https://example.org/l", "checked": "2026-01-01",
                                    "redistribution": "allowed"},
                        "endpoints": {"ep": {"host": "127.0.0.1", "path_template": "/api/ctgov",
                                             "allowed_content_types": ["application/json"], "wanted_kinds": ["trial_effect"], "params": {}}},
                    },
                    {
                        "id": "pubmed", "holds": "lit fixture", "status": "enabled", "requires_key": False,
                        "rate_limit": {"rps": 50},
                        "licence": {"id": "CC-BY-4.0", "terms_url": "https://example.org/l", "checked": "2026-01-01",
                                    "redistribution": "allowed"},
                        "endpoints": {"ep": {"host": "127.0.0.1", "path_template": "/api/pubmed",
                                             "allowed_content_types": ["application/xml"], "wanted_kinds": ["context"],
                                             "params": {"drop_tag": {"type": "terms", "required": False}}}},
                    },
                ],
            }
            al_p = os.path.join(td, "al.yaml")
            SIO.write_nofollow(td, "al.yaml", yaml.safe_dump(al_doc, sort_keys=False).encode("utf-8"), atomic=True)
            run_d = os.path.join(td, "run")
            os.makedirs(run_d)
            F = ACQ.Fetcher(run_d, al_p, resolver=lambda _h, _p: ["127.0.0.1"],
                            _allow_test_http=True, _test_port=srv.port, _allow_loopback_ip=True)
            r1 = F.fetch("svc_tab", "ep", {})
            r2 = F.fetch("ctgov", "ep", {})
            r3 = F.fetch("pubmed", "ep", {})
            # Extra fetch NOT promoted: its params must never appear in evidence/acquired_manifest.json
            F.fetch("pubmed", "ep", {"drop_tag": "UNKEPT QUERY 9911"})
            clean, err = SDK._sanitize_acquire_output({
                "keep": [r1["short_id"].lower(), r2["short_id"], r3["short_id"]],
                "wanted_map": {r1["short_id"]: ["population"], r2["short_id"]: ["trial_effect"], r3["short_id"]: ["context"]},
            }, run_d)
            if err or not clean or len(clean["keep"]) != 3:
                return "fail", f"short_id resolution failed: err={err}, clean={clean}"
            promo = ACQ.promote(run_d, clean["keep"], clean["wanted_map"], allowlist_path=al_p)
            if len(promo.get("promoted") or []) != 3:
                return "fail", f"promote did not promote all 3 files: {promo}"
            man_doc, man_raw = ACQ.read_manifest(run_d)
            if not isinstance(man_doc, dict) or man_raw is None or b"UNKEPT QUERY 9911" in man_raw:
                return "fail", "unkept acquire query params leaked into evidence/acquired_manifest.json"
            # Signed spec with acquired_inventory_sha256 produces zero false spec_changed_after_signoff findings
            from agents import stage_machine as SM
            SIO.write_nofollow(run_d, "decision_spec.yaml", b"schema_version: 1\n", atomic=True)
            SIO.write_nofollow(
                run_d, SM.SIGNOFF_FILE,
                json.dumps({"acquired_inventory_sha256": promo["inventory_sha256"]}).encode("utf-8"),
                atomic=True,
            )
            _ok_b = type("_SignedB", (), {"signoff_status": staticmethod(lambda _rd: "signed")})()
            sf_ok = SM.spec_signoff_findings(run_d, "lead", backend=_ok_b)
            if sf_ok:
                return "fail", f"clean acquired signoff raised false findings: {sf_ok}"
            SIO.write_nofollow(
                run_d, SM.SIGNOFF_FILE,
                json.dumps({"acquired_inventory_sha256": "0" * 64}).encode("utf-8"),
                atomic=True,
            )
            sf_bad = SM.spec_signoff_findings(run_d, "lead", backend=_ok_b)
            if not any(f.get("key") == "acquired_inventory" for f in sf_bad):
                return "fail", f"mismatched acquired_inventory_sha256 did not fail closed: {sf_bad}"
            views_dir = os.path.join(run_d, ACQ.VIEWS_ROOT)
            views_txt = [open(os.path.join(views_dir, fn), encoding="utf-8").read() for fn in os.listdir(views_dir)]
            if any(marker in t for t in views_txt):
                return "fail", "untrusted marker leaked into _views/*.schema.json"
            if not (any("NCT01234567" in t for t in views_txt) and any("12345678" in t for t in views_txt)):
                return "fail", "coded trial_summary or literature_index missing from _views"
            ct_rel = next(p for p in promo["promoted"] if p.endswith(".json"))
            xml_rel = next(p for p in promo["promoted"] if p.endswith(".xml"))
            csv_rel = next(p for p in promo["promoted"] if p.endswith(".csv"))
            ev_rel = f"{ACQ.EVIDENCE_VIEWS_ROOT}/{r2['fetch_id']}.txt"
            if not os.path.isfile(os.path.join(run_d, ev_rel)):
                return "fail", f"missing _evidence_views excerpt for ctgov: {ev_rel}"
            if (SDK.PathPolicy.acquired_read_denied("Read", {"file_path": ct_rel}, run_d, "draft_evidence") is not None
                    or SDK.PathPolicy.acquired_read_denied("Read", {"file_path": ev_rel}, run_d, "draft_evidence") is not None
                    or SDK.PathPolicy.acquired_read_denied("Read", {"file_path": ev_rel}, run_d, "draft_spec") is None
                    or SDK.PathPolicy.acquired_read_denied("Read", {"file_path": xml_rel}, run_d, "draft_evidence") is not None
                    or SDK.PathPolicy.acquired_read_denied("Read", {"file_path": csv_rel}, run_d, "draft_evidence") is None
                    or SDK.PathPolicy.acquired_read_denied("Read", {"file_path": ct_rel}, run_d, "draft_spec") is None):
                return "fail", "PathPolicy.acquired_read_denied mismatch on ctgov/_evidence_views/xml/csv"
            safe_msg = P._safe_acquired_err(
                f'Traceback (most recent call last):\n  File "data/derive/u.py", line 42, in main\n'
                f"SystemExit: missing code {marker}\n",
                "data/derive/u.py", [csv_rel],
            )
            if "SystemExit" not in safe_msg or "u.py:42" not in safe_msg or marker in safe_msg:
                return "fail", f"_safe_acquired_err failed SystemExit/prose rules: {safe_msg!r}"
    return "pass", "ACQUIRE short_id, coded _views (0 prose leak), EVIDENCE read policy, and SystemExit line preservation verified"


def _case_presign_spec_review() -> tuple[str, str]:
    import yaml
    from agents import analysis_backend as AB, stage_machine as SM
    from agents.v2_tasks import StubTasks
    from toolkit.spec import schema as SCH

    with tempfile.TemporaryDirectory() as td:
        d_b = os.path.join(td, "bounce")
        os.makedirs(d_b)
        p = SCH.toy_spec(d_b, n=6)
        raw = SCH.direct_toy(yaml.safe_load(open(p, encoding="utf-8")))
        raw["uncertainty"]["draws"] = 4
        SIO.remove_nofollow(d_b, "decision_spec.yaml")
        seen_fb: list[list[str]] = []

        class _RevTasks(StubTasks):
            def draft_spec(self, question, run_dir, feedback):
                seen_fb.append(list(feedback or []))
                return super().draft_spec(question, run_dir, feedback)

        rev_script = [
            {
                "verdict": "REVISE",
                "findings": [{"id": "SR-001", "severity": "HIGH", "check": "calibration",
                              "claim": "baseline is uncalibrated", "fix": "add calibration targets"}],
                "acquire_wanted": [],
            },
            {"verdict": "PASS", "findings": [], "acquire_wanted": []},
        ]
        st = SM.init_run(d_b, "Which package?", signoff="lead", derived_inputs=False)
        T = _RevTasks({"spec": raw, "review_spec": rev_script})
        status = SM.Machine(d_b, T, st, backend=AB.backend("toolkit"),
                            log=lambda *_: None, cross_engine_check=False).run()
        if status not in ("completed", "completed_scope_declared"):
            return "fail", f"pre-SIGN spec review bounce did not complete: {status!r}"
        if len(seen_fb) < 2 or not any("SR-001" in x for x in seen_fb[1]):
            return "fail", f"second draft_spec did not receive SR-001 feedback: {seen_fb}"
        sr1_p = os.path.join(d_b, "evidence", "spec_review_r1.json")
        if not os.path.isfile(sr1_p):
            return "fail", "missing evidence/spec_review_r1.json record"
        sr1_doc = json.load(open(sr1_p, encoding="utf-8"))
        if not isinstance(sr1_doc.get("deterministic_findings"), list) or not sr1_doc["deterministic_findings"]:
            return "fail", f"deterministic spec_critique findings missing from spec_review_r1.json: {sr1_doc}"

        # Cap enforcement: persistent REVISE never loops past MAX_PRE_SIGN_REVIEWS
        d_cap = os.path.join(td, "cap")
        os.makedirs(d_cap)
        p2 = SCH.toy_spec(d_cap, n=6)
        raw2 = SCH.direct_toy(yaml.safe_load(open(p2, encoding="utf-8")))
        raw2["uncertainty"]["draws"] = 4
        SIO.remove_nofollow(d_cap, "decision_spec.yaml")
        st2 = SM.init_run(d_cap, "Cap test?", signoff="lead", derived_inputs=False)
        T2 = StubTasks({"spec": raw2, "review_spec": {
            "verdict": "REVISE",
            "findings": [{"id": "SR-009", "severity": "HIGH", "check": "symmetry", "claim": "c", "fix": "f"}],
            "acquire_wanted": [],
        }})
        status2 = SM.Machine(d_cap, T2, st2, backend=AB.backend("toolkit"),
                             log=lambda *_: None, cross_engine_check=False).run()
        n_rev = sum(1 for c in T2.calls if c == "review_spec")
        if status2 not in ("completed", "completed_scope_declared") or n_rev != SM.MAX_PRE_SIGN_REVIEWS:
            return "fail", f"cap check failed: status={status2!r}, reviews={n_rev} != {SM.MAX_PRE_SIGN_REVIEWS}"

        # Follow-up ACQUIRE (round 2) promoting 0 new files must return to SPEC using Round-1 files, never pause
        from agents import acquire as ACQ
        d_f = os.path.join(td, "acq_r2_empty")
        os.makedirs(d_f)
        p3 = SCH.toy_spec(d_f, n=6)
        raw3 = SCH.direct_toy(yaml.safe_load(open(p3, encoding="utf-8")))
        raw3["uncertainty"]["draws"] = 4
        SIO.remove_nofollow(d_f, "decision_spec.yaml")
        routes_f = {"/api/csv": (200, "text/csv", b"unit,val\nu1,1\n", {})}
        with ACQ.AcquireFixtureServer(routes_f) as srv_f:
            al_f = {
                "version": 1, "wanted_kinds": ["population", "price"], "accepted_licences": ["CC-BY-4.0"],
                "sources": [{
                    "id": "svc_tab", "holds": "tabular fixture", "status": "enabled", "requires_key": False,
                    "rate_limit": {"rps": 50},
                    "licence": {"id": "CC-BY-4.0", "terms_url": "https://example.org/l",
                                "checked": "2026-01-01", "redistribution": "allowed"},
                    "endpoints": {"ep": {"host": "127.0.0.1", "path_template": "/api/csv",
                                         "allowed_content_types": ["text/csv"], "wanted_kinds": ["population", "price"],
                                         "params": {}}},
                }],
            }
            al_fp = os.path.join(td, "al_f.yaml")
            SIO.write_nofollow(td, "al_f.yaml", yaml.safe_dump(al_f, sort_keys=False).encode("utf-8"), atomic=True)
            acq_round = {"n": 0}

            def _stub_acq(_q, rd, _pkt):
                acq_round["n"] += 1
                if acq_round["n"] == 1:
                    f1 = ACQ.Fetcher(rd, al_fp, resolver=lambda _h, _p: ["127.0.0.1"],
                                     _allow_test_http=True, _test_port=srv_f.port, _allow_loopback_ip=True)
                    r1 = f1.fetch("svc_tab", "ep", {})
                    return {"keep": [r1["fetch_id"]], "wanted_map": {r1["fetch_id"]: ["population"]}}
                return {"keep": [], "wanted_map": {}}

            st3 = SM.init_run(d_f, "Round 2 empty follow-up?", signoff="lead", derived_inputs=False, acquire="auto")
            T3 = StubTasks({
                "spec": raw3, "acquire": _stub_acq,
                "review_spec": [
                    {"verdict": "REVISE", "findings": [{"id": "SR-002", "severity": "HIGH", "check": "price",
                                                        "claim": "missing price", "fix": "fetch price"}],
                     "acquire_wanted": ["price"]},
                    {"verdict": "PASS", "findings": [], "acquire_wanted": []},
                ],
            })
            m3 = SM.Machine(d_f, T3, st3, backend=AB.backend("toolkit"), log=lambda *_: None, cross_engine_check=False)
            m3.acquire_allowlist = al_fp
            status3 = m3.run()
            if status3 not in ("completed", "completed_scope_declared") or acq_round["n"] != 2:
                return "fail", f"follow-up ACQUIRE 0-new-files did not fall back to SPEC: status={status3!r}, rounds={acq_round['n']}"
    return "pass", f"pre-SIGN spec review bounces EVIDENCE->SPEC/ACQUIRE, falls back on empty round-2 acquire, and enforces cap={SM.MAX_PRE_SIGN_REVIEWS}"


def _case_calibration_holdout_e2e() -> tuple[str, str]:
    import csv as _csv
    import yaml
    from agents import analysis_backend as AB, stage_machine as SM
    from agents.v2_tasks import StubTasks
    from toolkit.analysis import contract as CT, run as AR

    with tempfile.TemporaryDirectory() as td:
        AR._direct_toy(td)
        hist_p = os.path.join(td, "history.csv")
        rows = list(_csv.DictReader(open(hist_p, newline="", encoding="utf-8")))
        train_rows = [r for r in rows if int(r["year"]) < 2020]
        hold_rows = [r for r in rows if int(r["year"]) == 2020]
        fields = list(rows[0].keys())
        for fn, subset in (("history.csv", train_rows), ("holdout.csv", hold_rows)):
            buf = [",".join(fields)] + [",".join(str(r[k]) for k in fields) for r in subset]
            SIO.write_nofollow(td, fn, ("\n".join(buf) + "\n").encode("utf-8"), atomic=True)
        raw = yaml.safe_load(open(os.path.join(td, "decision_spec.yaml"), encoding="utf-8"))
        raw["calibration"]["targets"]["holdout_csv"] = "holdout.csv"
        raw["calibration"]["targets"]["frame"] = {"band": "all", "source": "synthetic preflight panel"}
        raw["uncertainty"]["draws"] = 4
        SIO.remove_nofollow(td, "decision_spec.yaml")
        st = SM.init_run(td, "Calibrated allocation with holdout?", signoff="lead", derived_inputs=False)
        status = SM.Machine(td, StubTasks({"spec": raw}), st, backend=AB.backend("toolkit"),
                            log=lambda *_: None, cross_engine_check=False).run()
        gf = CT.gate_findings(td)
        csv_p = os.path.join(td, "analysis", "calibration_fit.csv")
        rep_p = os.path.join(td, "report.md")
        res_p = os.path.join(td, "results.md")
        if status not in ("completed", "completed_scope_declared") or gf:
            return "fail", f"calibrated holdout E2E status={status!r}, contract_findings={gf}"
        if not os.path.isfile(csv_p) or not os.path.isfile(rep_p) or not os.path.isfile(res_p):
            return "fail", "missing calibration_fit.csv, results.md, or report.md"
        csv_txt = open(csv_p, encoding="utf-8").read()
        rep_txt = open(rep_p, encoding="utf-8").read()
        if "holdout," not in csv_txt or "train," not in csv_txt:
            return "fail", f"calibration_fit.csv missing train/holdout splits: {csv_txt[:200]}"
        if "Empirical calibration fit and holdout validation" not in rep_txt:
            return "fail", "report.md missing calibration fit & holdout validation block"
    return "pass", "likelihood calibration + holdout_csv E2E wrote calibration_fit.csv, rendered results/report, 0 contract findings"


def _case_post_analyze_auto_amend_e2e() -> tuple[str, str]:
    import yaml
    from agents import analysis_backend as AB, stage_machine as SM
    from agents.v2_tasks import StubTasks
    from toolkit.analysis import contract as CT
    from toolkit.spec import schema as SCH

    with tempfile.TemporaryDirectory() as td:
        par = os.path.join(td, "parent")
        os.makedirs(par)
        p = SCH.toy_spec(par, n=6)
        raw = SCH.direct_toy(yaml.safe_load(open(p, encoding="utf-8")))
        raw["uncertainty"]["draws"] = 4
        raw.setdefault("analysis", {})["decision_tests"] = [{
            "id": "DT_orig", "type": "envelope", "values": [8500, 9500],
            "text": "Original envelope decision test",
        }]
        SIO.remove_nofollow(par, "decision_spec.yaml")

        seen_amend_fb: list[list[str]] = []

        class _AmendStub(StubTasks):
            def draft_amendment(self, question, run_dir, packet, feedback=None):
                seen_amend_fb.append(list(feedback or []))
                return super().draft_amendment(question, run_dir, packet, feedback)

        # Try 1 violates anti-p-hacking policy (removes an existing decision_test) -> refused;
        # Try 2 submits a valid additive decision_test addressing D-001 -> creates parent.amend1 -> completes!
        patches = [
            {
                "id": "bad_drop",
                "reason": "Remove existing test (must be refused by anti-p-hacking policy)",
                "motivated_by": {"findings": ["D-001"], "reason": "test refusal"},
                "spec": [{"remove": "analysis.decision_tests.0"}],
            },
            {
                "id": "post_r1_add_dt",
                "reason": "Add sensitivity test on budget envelope requested by critic D-001",
                "motivated_by": {"findings": ["D-001"], "reason": "address post-analysis critic finding"},
                "spec": [{"add": "analysis.decision_tests", "value": {
                    "id": "DT_amend_env", "type": "envelope", "values": [7000, 11000],
                    "text": "Does a wider envelope range change the plan?",
                }}],
            },
        ]
        # Child run passes Round-1 critique cleanly (no HIGH findings) -> delivers accepted report.md
        child_script = {"spec": raw}
        parent_script = {
            "spec": raw,
            "critics": {1: {"critique-domain": [{
                "id": "D-001", "severity": "HIGH", "category": "METHODS", "target_stage": "PLAN",
                "claim": "Sensitivity envelope range is too narrow.",
                "fix_requires": "Owner amendment: add wider envelope decision test DT_amend_env.",
            }]}},
            "draft_amendment": patches,
            "child_script": child_script,
        }
        SM.init_run(par, "Which package?", max_rounds=2, signoff="lead", budget_usd=30.0, derived_inputs=False)
        T = _AmendStub(parent_script)
        status = SM.run_v2(
            "Which package?", par, T, max_rounds=2, signoff="lead",
            budget_usd=30.0, log=lambda *_: None, backend=AB.backend("toolkit"),
            cross_engine_check=False,
        )
        if status not in ("completed", "completed_scope_declared"):
            return "fail", f"auto-amendment E2E did not complete in child: status={status!r}"
        if len(seen_amend_fb) < 2 or not any("policy refused" in str(x) for x in seen_amend_fb[1]):
            return "fail", f"anti-p-hacking Try-1 refusal was not fed back to Try 2: {seen_amend_fb}"
        p_st = SM.load_state(par)
        p_meta = json.load(open(os.path.join(par, "metadata.json"), encoding="utf-8"))
        child = p_meta.get("amended_to")
        if p_st is None or p_st.status != SM.AMENDED_PROVISIONAL or not child or not os.path.isdir(child):
            return "fail", f"parent did not record amended_provisional + amended_to: st={p_st and p_st.status}, child={child!r}"
        gf = CT.gate_findings(child)
        rep_p = os.path.join(child, "report.md")
        am_rec_p = os.path.join(child, "amendment_record.json")
        if gf or not os.path.isfile(rep_p) or not os.path.isfile(am_rec_p):
            return "fail", f"child missing report/record or has contract findings: gf={gf}"
        rep_txt = open(rep_p, encoding="utf-8").read()
        if "Provisional amendment of the signed spec" not in rep_txt or "D-001" not in rep_txt:
            return "fail", "child report.md missing provisional amendment audit trail and triggering finding D-001"

        # Depth cap: if child ALSO hits a critic HIGH, depth=1 must NOT spawn parent.amend1.amend1
        par2 = os.path.join(td, "cap_parent")
        os.makedirs(par2)
        p2 = SCH.toy_spec(par2, n=6)
        raw2 = SCH.direct_toy(yaml.safe_load(open(p2, encoding="utf-8")))
        raw2["uncertainty"]["draws"] = 4
        SIO.remove_nofollow(par2, "decision_spec.yaml")
        cap_critic = {1: {"critique-domain": [{
            "id": "D-009", "severity": "HIGH", "category": "METHODS", "target_stage": "PLAN",
            "claim": "Still missing sensitivity.", "fix_requires": "Owner amendment: add another test.",
        }]}}
        valid_p = {
            "id": "cap_r1", "reason": "Add test", "motivated_by": {"findings": ["D-009"], "reason": "cap"},
            "spec": [{"add": "analysis.decision_tests", "value": {
                "id": "DT_cap1", "type": "envelope", "values": [7500, 10500], "text": "cap test",
            }}],
        }
        SM.init_run(par2, "Depth cap?", max_rounds=2, signoff="lead", budget_usd=30.0, derived_inputs=False)
        T_cap = StubTasks({
            "spec": raw2, "critics": cap_critic, "draft_amendment": valid_p,
            "child_script": {"spec": raw2, "critics": cap_critic, "draft_amendment": valid_p},
        })
        st_cap = SM.run_v2(
            "Depth cap?", par2, T_cap, max_rounds=2, signoff="lead",
            budget_usd=30.0, log=lambda *_: None, backend=AB.backend("toolkit"),
            cross_engine_check=False, max_ratchet_rounds=1,
        )
        c_cap = json.load(open(os.path.join(par2, "metadata.json"), encoding="utf-8")).get("amended_to")
        if st_cap != "paused:awaiting_scope_signoff" or not c_cap or os.path.exists(f"{c_cap}.amend1"):
            return "fail", f"depth cap failed: status={st_cap!r}, child={c_cap!r}, grandchild={os.path.exists(f'{c_cap}.amend1') if c_cap else None}"

        # Rollback guard: if a completed parent spawns .amend1 and .amend1 stalls BEFORE completing ANALYZE
        # (e.g. out-of-budget/failed rebuild), run_v2 must revert amended_to, record amendment_aborted, render
        # parent's pending report.md, and preserve parent's completed analysis.
        par3 = os.path.join(td, "revert_parent")
        os.makedirs(par3)
        p3 = SCH.toy_spec(par3, n=6)
        raw3 = SCH.direct_toy(yaml.safe_load(open(p3, encoding="utf-8")))
        raw3["uncertainty"]["draws"] = 4
        SIO.remove_nofollow(par3, "decision_spec.yaml")

        class _PreAnalyzeFailBackend:
            def __init__(self, inner):
                self._inner = inner
                self.candidates = None

            def __getattr__(self, name):
                return getattr(self._inner, name)

            def validate(self, spec_path):
                if ".amend1" in os.path.abspath(spec_path):
                    return ["simulated pre-ANALYZE failure in amendment child"]
                return self._inner.validate(spec_path)

        SM.init_run(par3, "Rollback guard?", max_rounds=2, signoff="lead", budget_usd=30.0, derived_inputs=False)
        T_rev = StubTasks({
            "spec": raw3, "critics": cap_critic, "draft_amendment": valid_p,
            "child_script": {"spec": raw3},
        })
        st_rev = SM.run_v2(
            "Rollback guard?", par3, T_rev, max_rounds=2, signoff="lead",
            budget_usd=30.0, log=lambda *_: None, backend=_PreAnalyzeFailBackend(AB.backend("toolkit")),
            cross_engine_check=False,
        )
        m3 = json.load(open(os.path.join(par3, "metadata.json"), encoding="utf-8"))
        if (st_rev != "paused:awaiting_scope_signoff"
                or m3.get("amended_to") is not None
                or not isinstance(m3.get("amendment_aborted"), dict)
                or not os.path.isfile(os.path.join(par3, "report.md"))):
            return "fail", f"rollback guard failed: status={st_rev!r}, meta_keys={sorted(m3)}, report={os.path.isfile(os.path.join(par3, 'report.md'))}"
    return "pass", "post-ANALYZE auto-amendment enforces anti-p-hacking policy, completes in v2 child, enforces depth cap, and reverts pre-ANALYZE child failures"


def _case_ratchet_commit_on_success() -> tuple[str, str]:
    """Commit-on-success ratchet checkpointing: parent report.md is sealed BEFORE child starts,
    parent metadata never flips amended_to until child finishes ANALYZE (survives simulated SIGKILL),
    and wall-clock reserve skips spawning when deadline is near."""
    import yaml
    from agents import analysis_backend as AB
    from agents import stage_machine as SM
    from agents.v2_tasks import StubTasks
    from lib import safe_io as SIO
    from toolkit.spec import schema as SCH

    with tempfile.TemporaryDirectory() as td:
        par = os.path.join(td, "sigkill_parent")
        os.makedirs(par)
        p0 = SCH.toy_spec(par, n=6)
        raw = SCH.direct_toy(yaml.safe_load(open(p0, encoding="utf-8")))
        raw["uncertainty"]["draws"] = 4
        SIO.remove_nofollow(par, "decision_spec.yaml")

        hi_crit = {1: {"critique-domain": [{
            "id": "D-101", "severity": "HIGH", "category": "METHODS", "target_stage": "PLAN",
            "claim": "Missing sensitivity test.", "fix_requires": "Owner amendment: add envelope test.",
        }]}}
        patch = {
            "id": "r1_test", "reason": "Add test", "motivated_by": {"findings": ["D-101"], "reason": "fix"},
            "spec": [{"add": "analysis.decision_tests", "value": {
                "id": "DT_r1", "type": "envelope", "values": [7000, 11000], "text": "r1 test",
            }}],
        }
        mid_snapshot: dict = {}

        class _SigkillSimTasks(StubTasks):
            def for_run_dir(self, child_dir: str):
                # Inspect parent state BEFORE child even starts — simulates SIGKILL inside child!
                mid_snapshot["parent_report_exists"] = os.path.isfile(os.path.join(par, "report.md"))
                mid_snapshot["parent_meta"] = json.load(open(os.path.join(par, "metadata.json"), encoding="utf-8"))
                mid_snapshot["parent_state"] = SM.load_state(par)
                mid_snapshot["manifest"] = json.load(open(os.path.join(par, SM.RATCHET_MANIFEST), encoding="utf-8"))
                raise RuntimeError("simulated_mid_child_sigkill")

        SM.init_run(par, "Commit on success?", max_rounds=2, signoff="lead", budget_usd=30.0, derived_inputs=False)
        try:
            SM.run_v2(
                "Commit on success?", par, _SigkillSimTasks({"spec": raw, "critics": hi_crit, "draft_amendment": patch}),
                max_rounds=2, signoff="lead", budget_usd=30.0, log=lambda *_: None,
                backend=AB.backend("toolkit"), cross_engine_check=False,
            )
            return "fail", "expected simulated crash inside child was not raised"
        except RuntimeError as e:
            if "simulated_mid_child_sigkill" not in str(e):
                raise
        p_meta = mid_snapshot.get("parent_meta") or {}
        p_st = mid_snapshot.get("parent_state")
        man = mid_snapshot.get("manifest") or {}
        if (not mid_snapshot.get("parent_report_exists")
                or p_meta.get("amended_to") is not None
                or not p_meta.get("pending_ratchet_child")
                or p_st is None or p_st.state == "FINAL"
                or os.path.realpath(str(man.get("active_verified") or "")) != os.path.realpath(par)):
            return "fail", (
                f"commit-on-success violated mid-child: report={mid_snapshot.get('parent_report_exists')}, "
                f"amended_to={p_meta.get('amended_to')!r}, state={p_st and p_st.state}, "
                f"active_verified={man.get('active_verified')!r}"
            )

        # Wall-clock reserve guard: when deadline is < MIN_RATCHET_WALL_RESERVE_S away, do not spawn child
        par_w = os.path.join(td, "wall_parent")
        os.makedirs(par_w)
        pw0 = SCH.toy_spec(par_w, n=6)
        raw_w = SCH.direct_toy(yaml.safe_load(open(pw0, encoding="utf-8")))
        raw_w["uncertainty"]["draws"] = 4
        SIO.remove_nofollow(par_w, "decision_spec.yaml")
        SM.init_run(par_w, "Wall reserve?", max_rounds=2, signoff="lead", budget_usd=30.0, derived_inputs=False)
        prev_dl = os.environ.get("MA_WALL_DEADLINE_EPOCH")
        os.environ["MA_WALL_DEADLINE_EPOCH"] = str(time.time() + 120.0)
        try:
            st_w = SM.run_v2(
                "Wall reserve?", par_w, StubTasks({"spec": raw_w, "critics": hi_crit, "draft_amendment": patch}),
                max_rounds=2, signoff="lead", budget_usd=30.0, log=lambda *_: None,
                backend=AB.backend("toolkit"), cross_engine_check=False,
            )
        finally:
            if prev_dl is None:
                os.environ.pop("MA_WALL_DEADLINE_EPOCH", None)
            else:
                os.environ["MA_WALL_DEADLINE_EPOCH"] = prev_dl
        if st_w != "paused:awaiting_scope_signoff" or os.path.exists(f"{par_w}.amend1"):
            return "fail", f"wall reserve guard did not skip amendment: status={st_w!r}"
    return "pass", "commit-on-success seals parent report before child, leaves amended_to unset on mid-child crash, and honors wall-clock reserve"


def _case_ratchet_multi_round_carryover() -> tuple[str, str]:
    """Multi-round monotonic ratchet (v1 -> v2 -> v3) with unchanged built-engine carryover:
    v1 builds & admits a closed_form engine once; v2 and v3 amend decision_tests without rebuilding
    (0 build_engine / critique_engine calls in v2 & v3!), advancing ratchet_manifest.active_verified to v3."""
    import shlex
    from agents import analysis_backend as AB
    from agents import stage_machine as SM
    from agents.v2_tasks import StubTasks
    from lib import safe_io as SIO
    from toolkit.engines.built import worker as BWORK

    dev_un = BWORK.engine_sandbox_kind() is None
    with tempfile.TemporaryDirectory() as td:
        par = os.path.join(td, "carry_v1")
        os.makedirs(par)
        SIO.write_nofollow(par, "units.csv", b"unit_id,grp,pop,haz\nu1,g0,5000,0.2\nu2,g1,5000,0.3\n", atomic=True)
        b_cf = _cf_preflight_build()
        sp = {
            "schema_version": 1, "question": "Carryover ratchet?", "decision_maker": "DM",
            "decision_date": "2026-01-01", "horizon": {"start": 0.0, "stop": 1.0},
            "decision_units": {
                "csv": "units.csv", "id": "unit_id",
                "populations": {"all": {"column": "pop", "age_groups": ["all"]}},
                "engine_attributes": {"N": {"column": "pop"}, "haz": {"column": "haz"}},
            },
            "options": {
                "populations": {"total": "pop"},
                "components": {"comp_a": {}},
                "packages": {"generate": True},
                "engine_map": {"comp_a": {"comp_a": 1}},
                "prices": {"base_year": "2024", "index": {"2024": 1.0}},
                "cost_items": [{"id": "ca", "component": "comp_a", "value": 1.0, "price_year": "2024",
                                "price_rule": "as_published", "basis": "per_person", "includes": ["x"]}],
            },
            "objective": {"outcome": "cases", "horizon": [0, 1], "discounting": "none"},
            "constraints": {"envelope_usd": 9000},
            "comparator": {"package": "none", "text": "no package"},
            "outcomes_reported": ["cases"],
            "calibration": {"method": "none"},
            "evidence": {"dossier": "evidence_dossier.yaml"},
            "uncertainty": {
                "sources": [{"kind": "costs", "items": {"ca": [0.8, 1.2]}}],
                "excluded": [{"kind": k, "reason": "preflight"} for k in ("engine_parameters", "calibration", "emulator")],
            },
            "analysis": {
                "evaluation": "direct",
                "stability": {"holdout_group": "grp", "covariates": ["haz"]},
                "sensitivity": {"parameters": ["eff_a"]},
                "decision_tests": [],
            },
            "engine": {"build": b_cf},
            "deliverable": {
                "kind": "package_per_unit", "allocation_file": "allocation_optimized.csv",
                "columns": {"unit": "unit", "package": "package", "value": "cases_averted"},
                "headline": {"name": "total_cases_averted", "outcome": "cases"},
            },
        }
        ev_entry = {
            "parameter:eff_a": {
                "model_value": 0.4, "model_source": "dossier:E1",
                "observations": [{"source": "Fixture study", "where": "Table 1", "year": 2025,
                                  "sites": 1, "n": 500, "sampling_frame": "general population", "value": 0.4}],
                "comparison": "matches fixture", "chosen": {"value": 0.4, "rule": "fixture"},
            },
        }
        real_b = AB.backend("toolkit")

        class _CarryBackend:
            settings_paths = getattr(real_b, "settings_paths", AB.SETTINGS_PATHS)
            pre_sign_problems = real_b.pre_sign_problems
            sign = real_b.sign
            signed_sha = real_b.signed_sha
            choice_spec = real_b.choice_spec
            eligible_engines = staticmethod(lambda _s: [])
            validate = staticmethod(lambda _p: [])
            gate_findings = staticmethod(lambda _r: [])
            spec_violations = staticmethod(lambda _r: [])
            registry_violations = staticmethod(lambda _r: [])
            headline = staticmethod(lambda _r: {"point": 1.0})

            @staticmethod
            def signoff_status(rd):
                st_s = real_b.signoff_status(rd)
                if dev_un and st_s == "preconditions_failed":
                    from toolkit.spec import signoff as _SO
                    rec_s = _SO._spec_record(rd)
                    if rec_s and _SO._sha(os.path.join(rd, _SO.SPEC)) == (rec_s.get("sha256") or {}).get(_SO.SPEC):
                        return "signed"
                return st_s

            @staticmethod
            def pipeline_steps(_sp, _rd):
                code = (
                    "import json, os; os.makedirs('analysis', exist_ok=True); "
                    "open('analysis/analysis.json', 'w').write(json.dumps({'headline': {'point': 1.0}})); "
                    "open('analysis/manifest.json', 'w').write(json.dumps({'status': 'ok'})); "
                    "open('results.md', 'w').write('# Results\\n'); "
                    "open('analysis/allocation_optimized.csv', 'w').write('unit,package,cases_averted\\nu1,comp_a,1.0\\n')"
                )
                return [{"id": "analyze", "run": f"{shlex.quote(sys.executable)} -c {shlex.quote(code)}",
                         "inputs": ["decision_spec.yaml", "engine_choice.json", "engine_build/admission.json"],
                         "outputs": ["analysis/analysis.json", "analysis/manifest.json", "results.md",
                                     "analysis/allocation_optimized.csv"]}]

        cf_files = _cf_preflight_files(eff_mult=1.0, tag="v1")
        v1_crit = {1: {"critique-domain": [{
            "id": "D-201", "severity": "HIGH", "category": "METHODS", "target_stage": "PLAN",
            "claim": "Add envelope test 1.", "fix_requires": "Owner amendment: add DT_1.",
            "done_when": {"file": "decision_spec.yaml", "contains": "DT_1"},
        }]}}
        v2_crit = {1: {"critique-domain": [{
            "id": "D-202", "severity": "HIGH", "category": "METHODS", "target_stage": "PLAN",
            "claim": "Add envelope test 2.", "fix_requires": "Owner amendment: add DT_2.",
            "done_when": {"file": "decision_spec.yaml", "contains": "DT_2"},
        }]}}
        p_v2 = {
            "id": "ratchet_v2", "reason": "Add DT_1", "motivated_by": {"findings": ["D-201"], "reason": "r2"},
            "spec": [{"add": "analysis.decision_tests", "value": {
                "id": "DT_1", "type": "envelope", "values": [7000.0, 11000.0], "text": "dt1",
            }}],
        }
        p_v3 = {
            "id": "ratchet_v3", "reason": "Add DT_2", "motivated_by": {"findings": ["D-202"], "reason": "r3"},
            "spec": [{"add": "analysis.decision_tests", "value": {
                "id": "DT_2", "type": "envelope", "values": [6000.0, 12000.0], "text": "dt2",
            }}],
        }
        settings_doc = {"uncertainty": {"draws": 4, "seed": 1}}
        v3_script = {"spec": sp, "settings": settings_doc, "evidence": ev_entry, "build_engine": cf_files, "critics": {}}
        v2_script = {"spec": sp, "settings": settings_doc, "evidence": ev_entry, "build_engine": cf_files,
                     "critics": v2_crit, "draft_amendment": p_v3, "child_script": v3_script}
        v1_tasks = StubTasks({"spec": sp, "settings": settings_doc, "evidence": ev_entry, "build_engine": cf_files,
                              "critics": v1_crit, "draft_amendment": p_v2, "child_script": v2_script})

        SM.init_run(par, "Carryover ratchet?", max_rounds=2, signoff="lead", budget_usd=60.0,
                    derived_inputs=False, engine_unsandboxed=dev_un)
        st_final = SM.run_v2(
            "Carryover ratchet?", par, v1_tasks, max_rounds=2, signoff="lead", budget_usd=60.0,
            log=lambda *_: None, backend=_CarryBackend(), cross_engine_check=False,
            engine_unsandboxed=dev_un, max_ratchet_rounds=3,
        )
        v2_dir = f"{par}.amend1"
        v3_dir = f"{v2_dir}.amend1"
        if not os.path.isdir(v2_dir) or not os.path.isdir(v3_dir):
            return "fail", f"v1->v2->v3 chain missing: status={st_final!r}, v2={os.path.isdir(v2_dir)}, v3={os.path.isdir(v3_dir)}"
        v2_tasks = v1_tasks.child_tasks[0] if v1_tasks.child_tasks else None
        v3_tasks = v2_tasks.child_tasks[0] if (v2_tasks and v2_tasks.child_tasks) else None
        v1_builds = [c for c in v1_tasks.calls if c.startswith("build_engine")]
        v2_builds = [c for c in (v2_tasks.calls if v2_tasks else []) if c.startswith("build_engine")]
        v3_builds = [c for c in (v3_tasks.calls if v3_tasks else []) if c.startswith("build_engine")]
        v2_revs = [c for c in (v2_tasks.calls if v2_tasks else []) if c.startswith("critique_engine")]
        v3_revs = [c for c in (v3_tasks.calls if v3_tasks else []) if c.startswith("critique_engine")]
        man = json.load(open(os.path.join(par, SM.RATCHET_MANIFEST), encoding="utf-8"))
        if (len(v1_builds) != 1 or v2_builds or v3_builds or v2_revs or v3_revs
                or os.path.realpath(str(man.get("active_verified") or "")) != os.path.realpath(v3_dir)):
            return "fail", (
                f"engine carryover or manifest failed: v1_builds={v1_builds}, v2_builds={v2_builds}, "
                f"v3_builds={v3_builds}, v2_revs={v2_revs}, v3_revs={v3_revs}, "
                f"active_verified={man.get('active_verified')!r}, status={st_final!r}"
            )
    return "pass", f"v1->v2->v3 monotonic ratchet carried over verified built engine (0 rebuilds/re-reviews in v2/v3, status={st_final})"


def _case_fast_verify_mcp_loop() -> tuple[str, str]:
    """`mcp__verify__*` helpers (`data_audit`, `fit_holdout`, `accounting`) detect thin/truncated data,
    run read-only point accounting without creating analysis/, and enforce MAX_VERIFY_CALLS."""
    import yaml
    from agents import v2_sdk_tasks as SDK
    from lib import safe_io as SIO
    from toolkit.spec import cea as CEASPEC

    with tempfile.TemporaryDirectory() as td:
        sp = CEASPEC.toy_cea_spec(td, standalone=True)
        SIO.write_nofollow(td, "decision_spec.yaml", yaml.safe_dump(sp, sort_keys=False).encode("utf-8"), atomic=True)
        calls = {"n": 0}
        r_da = SDK._run_verify_probe(td, "data_audit", calls)
        r_fh = SDK._run_verify_probe(td, "fit_holdout", calls)
        r_ac = SDK._run_verify_probe(td, "accounting", calls)
        if not (r_da.get("ok") and r_fh.get("ok") and r_ac.get("ok") and "cea_point" in r_ac):
            return "fail", f"verify probes failed on toy CEA spec: da={r_da}, fh={r_fh}, ac={r_ac}"
        if os.path.exists(os.path.join(td, "analysis")):
            return "fail", "verify probes mutated run_dir/analysis/"
        calls["n"] = SDK.MAX_VERIFY_CALLS
        r_cap = SDK._run_verify_probe(td, "data_audit", calls)
        if r_cap.get("ok") is not False or r_cap.get("status") != "limit_reached":
            return "fail", f"MAX_VERIFY_CALLS cap not enforced: {r_cap}"
    return "pass", "mcp__verify__* probes (data_audit, fit_holdout, accounting) succeed read-only and enforce call cap"


def _case_parallel_research_threads() -> tuple[str, str]:
    """Parallel ticket-driven research threads fan out concurrently (barrier-verified), promote
    acquired bytes via acquire.promote() (0444), write research/synthesis_packet.json, and feed
    research_synthesis into draft_amendment to produce a verified v2 child run."""
    import threading
    import yaml
    from agents import acquire as ACQ
    from agents import analysis_backend as AB
    from agents import research_threads as RT
    from agents import stage_machine as SM
    from agents.v2_tasks import StubTasks
    from toolkit.spec import schema as SCH

    with tempfile.TemporaryDirectory() as td:
        par = os.path.join(td, "threads_parent")
        os.makedirs(par)
        p0 = SCH.toy_spec(par, n=6)
        raw = SCH.direct_toy(yaml.safe_load(open(p0, encoding="utf-8")))
        raw["uncertainty"]["draws"] = 4
        SIO.remove_nofollow(par, "decision_spec.yaml")

        routes = {"/api/series.csv": (200, "text/csv", b"unit,year,val\nu1,2024,10\n", {})}
        with ACQ.AcquireFixtureServer(routes) as srv:
            al_doc = {
                "version": 1,
                "wanted_kinds": ["population", "burden", "coverage", "trial_effect", "price", "context"],
                "accepted_licences": ["CC-BY-4.0"],
                "sources": [{
                    "id": "pf_surv", "holds": "preflight fixture", "status": "enabled", "requires_key": False,
                    "rate_limit": {"rps": 50},
                    "licence": {"id": "CC-BY-4.0", "terms_url": "https://example.org/l",
                                "checked": "2026-01-01", "redistribution": "allowed"},
                    "endpoints": {"rows": {"host": "127.0.0.1", "path_template": "/api/series.csv",
                                           "allowed_content_types": ["text/csv"], "wanted_kinds": ["burden"],
                                           "params": {}}},
                }],
            }
            al_p = os.path.join(td, "al_pf_threads.yaml")
            SIO.write_nofollow(td, "al_pf_threads.yaml", yaml.safe_dump(al_doc, sort_keys=False).encode("utf-8"), atomic=True)

            bar = threading.Barrier(3, timeout=5.0)
            seen_threads: list[str] = []
            seen_lock = threading.Lock()
            seen_syn: list[dict] = []

            def _run_th(tid, _q, rd, _pkt):
                bar.wait()
                with seen_lock:
                    seen_threads.append(tid)
                if tid == "data_forensics":
                    f = ACQ.Fetcher(rd, al_p, resolver=lambda _h, _p: ["127.0.0.1"],
                                    _allow_test_http=True, _test_port=srv.port, _allow_loopback_ip=True)
                    r = f.fetch("pf_surv", "rows", {}, wanted=["burden"])
                    return {
                        "summary": "fetched full unfiltered series",
                        "keep_fetches": [r["short_id"]],
                        "wanted_map": {r["short_id"]: ["burden"]},
                        "recommendations": ["incorporate acquired burden series"],
                    }
                return {
                    "summary": f"{tid} verified diagnostics",
                    "recommendations": [f"apply {tid} fix"],
                    "proposed_ops": [{"add": "analysis.decision_tests", "value": {
                        "id": f"DT_{tid}", "type": "envelope", "values": [7000, 11000], "text": f"{tid} test",
                    }}],
                }

            def _draft_amend(_q, _rd, pkt, _fb):
                if isinstance(pkt.get("research_synthesis"), dict):
                    seen_syn.append(pkt["research_synthesis"])
                return {
                    "id": "threads_v2",
                    "reason": "Fold verified 3-thread synthesis into v2",
                    "motivated_by": {"findings": ["D-301", "D-302", "D-303"], "reason": "parallel threads"},
                    "spec": [{"add": "analysis.decision_tests", "value": {
                        "id": "DT_threads_v2", "type": "envelope", "values": [7000, 11000], "text": "thread test",
                    }}],
                }

            critics = {1: {"critique-domain": [
                {"id": "D-301", "severity": "HIGH", "category": "METHODS", "target_stage": "PLAN",
                 "claim": "Surveillance dataset shows pagination truncation.",
                 "fix_requires": "Owner amendment: fetch unfiltered dataset."},
                {"id": "D-302", "severity": "HIGH", "category": "METHODS", "target_stage": "PLAN",
                 "claim": "Holdout WAPE exceeds threshold with calibration bound hits.",
                 "fix_requires": "Owner amendment: recheck calibration scale."},
                {"id": "D-303", "severity": "HIGH", "category": "METHODS", "target_stage": "PLAN",
                 "claim": "Comparator cost-effectiveness price surface missing.",
                 "fix_requires": "Owner amendment: add price threshold test."},
            ]}}
            # Bind acquire_allowlist onto Machine for offline fixture promotion
            orig_init = SM.Machine.__init__

            def _patched_init(self, *a, **kw):
                orig_init(self, *a, **kw)
                self.acquire_allowlist = al_p

            SM.Machine.__init__ = _patched_init
            try:
                SM.init_run(par, "Parallel threads?", max_rounds=2, signoff="lead", budget_usd=40.0,
                            derived_inputs=False, threads="auto")
                T = StubTasks({
                    "spec": raw,
                    "critics": critics,
                    "threads": _run_th,
                    "draft_amendment": _draft_amend,
                    "child_script": {"spec": raw},
                })
                st_out = SM.run_v2(
                    "Parallel threads?", par, T, max_rounds=2, signoff="lead",
                    budget_usd=40.0, log=lambda *_: None, backend=AB.backend("toolkit"),
                    cross_engine_check=False, threads="auto",
                )
            finally:
                SM.Machine.__init__ = orig_init

            syn_p = os.path.join(par, RT.SYNTHESIS_REL)
            tickets = RT.load_tickets(par)
            v2_dir = f"{par}.amend1"
            if (st_out not in ("completed", "completed_scope_declared")
                    or len(seen_threads) != 3
                    or not seen_syn
                    or not os.path.isfile(syn_p)
                    or not seen_syn[0].get("promoted")
                    or not all(t.get("status") == "proposed" for t in tickets)
                    or not os.path.isdir(v2_dir)):
                return "fail", (
                    f"parallel research threads failed: status={st_out!r}, threads={seen_threads}, "
                    f"syn={bool(seen_syn)}, promoted={seen_syn[0].get('promoted') if seen_syn else None}, "
                    f"tickets={[t.get('status') for t in tickets]}"
                )
    return "pass", "3 concurrent research threads promoted 0444 bytes, wrote synthesis_packet.json, and fed verified v2 patch"


def _case_owner_gate_steer_lifecycle() -> tuple[str, str]:
    """Full 3-gate `--signoff owner` flow via gate_control.py: SIGN revise -> approve ->
    ENGINE_SIGN revise -> approve -> OWNER_DECISION ratchet steer (with thread + carryover +
    interactive child pause) -> v2 approve -> commit-on-success promotion to v2."""
    import shlex
    from agents import analysis_backend as AB
    from agents import gate_control as GC
    from agents import stage_machine as SM
    from agents.v2_tasks import StubTasks
    from toolkit.engines.built import worker as BWORK

    dev_un = BWORK.engine_sandbox_kind() is None
    with tempfile.TemporaryDirectory() as td:
        par = os.path.join(td, "owner_v1")
        os.makedirs(par)
        SIO.write_nofollow(par, "units.csv", b"unit_id,grp,pop,haz\nu1,g0,5000,0.2\nu2,g1,5000,0.3\n", atomic=True)
        b_cf = _cf_preflight_build()
        sp = {
            "schema_version": 1, "question": "Owner lifecycle?", "decision_maker": "DM",
            "decision_date": "2026-01-01", "horizon": {"start": 0.0, "stop": 1.0},
            "decision_units": {
                "csv": "units.csv", "id": "unit_id",
                "populations": {"all": {"column": "pop", "age_groups": ["all"]}},
                "engine_attributes": {"N": {"column": "pop"}, "haz": {"column": "haz"}},
            },
            "options": {
                "populations": {"total": "pop"},
                "components": {"comp_a": {}},
                "packages": {"generate": True},
                "engine_map": {"comp_a": {"comp_a": 1}},
                "prices": {"base_year": "2024", "index": {"2024": 1.0}},
                "cost_items": [{"id": "ca", "component": "comp_a", "value": 1.0, "price_year": "2024",
                                "price_rule": "as_published", "basis": "per_person", "includes": ["x"]}],
            },
            "objective": {"outcome": "cases", "horizon": [0, 1], "discounting": "none"},
            "constraints": {"envelope_usd": 9000},
            "comparator": {"package": "none", "text": "no package"},
            "outcomes_reported": ["cases"],
            "calibration": {"method": "none"},
            "evidence": {"dossier": "evidence_dossier.yaml"},
            "uncertainty": {
                "sources": [{"kind": "costs", "items": {"ca": [0.8, 1.2]}}],
                "excluded": [{"kind": k, "reason": "preflight"} for k in ("engine_parameters", "calibration", "emulator")],
            },
            "analysis": {
                "evaluation": "direct",
                "stability": {"holdout_group": "grp", "covariates": ["haz"]},
                "sensitivity": {"parameters": ["eff_a"]},
                "decision_tests": [],
            },
            "engine": {"build": b_cf},
            "deliverable": {
                "kind": "package_per_unit", "allocation_file": "allocation_optimized.csv",
                "columns": {"unit": "unit", "package": "package", "value": "cases_averted"},
                "headline": {"name": "total_cases_averted", "outcome": "cases"},
            },
        }
        ev_entry = {
            "parameter:eff_a": {
                "model_value": 0.4, "model_source": "dossier:E1",
                "observations": [{"source": "Fixture study", "where": "Table 1", "year": 2025,
                                  "sites": 1, "n": 500, "sampling_frame": "general population", "value": 0.4}],
                "comparison": "matches fixture", "chosen": {"value": 0.4, "rule": "fixture"},
            },
        }
        real_b = AB.backend("toolkit")

        class _OwnerBackend:
            settings_paths = getattr(real_b, "settings_paths", AB.SETTINGS_PATHS)
            pre_sign_problems = real_b.pre_sign_problems
            sign = real_b.sign
            signed_sha = real_b.signed_sha
            choice_spec = real_b.choice_spec
            eligible_engines = staticmethod(lambda _s: [])
            validate = staticmethod(lambda _p: [])
            gate_findings = staticmethod(lambda _r: [])
            spec_violations = staticmethod(lambda _r: [])
            registry_violations = staticmethod(lambda _r: [])
            headline = staticmethod(lambda _r: {"point": 1.0})

            @staticmethod
            def signoff_status(rd):
                st_s = real_b.signoff_status(rd)
                if dev_un and st_s == "preconditions_failed":
                    from toolkit.spec import signoff as _SO
                    rec_s = _SO._spec_record(rd)
                    if rec_s and _SO._sha(os.path.join(rd, _SO.SPEC)) == (rec_s.get("sha256") or {}).get(_SO.SPEC):
                        return "signed"
                return st_s

            @staticmethod
            def pipeline_steps(_sp, _rd):
                code = (
                    "import json, os; os.makedirs('analysis', exist_ok=True); "
                    "open('analysis/analysis.json', 'w').write(json.dumps({'headline': {'point': 1.0}})); "
                    "open('analysis/manifest.json', 'w').write(json.dumps({'status': 'ok'})); "
                    "open('results.md', 'w').write('# Results\\n'); "
                    "open('analysis/allocation_optimized.csv', 'w').write('unit,package,cases_averted\\nu1,comp_a,1.0\\n')"
                )
                return [{"id": "analyze", "run": f"{shlex.quote(sys.executable)} -c {shlex.quote(code)}",
                         "inputs": ["decision_spec.yaml", "engine_choice.json", "engine_build/admission.json"],
                         "outputs": ["analysis/analysis.json", "analysis/manifest.json", "results.md",
                                     "analysis/allocation_optimized.csv"]}]

        seen_spec_fb: list[list[str]] = []
        seen_eng_fb: list[list[str]] = []
        seen_rt_thread: list[str] = []

        class _OwnerTasks(StubTasks):
            def draft_spec(self, question, run_dir, feedback):
                seen_spec_fb.append(list(feedback or []))
                return super().draft_spec(question, run_dir, feedback)

            def build_engine(self, run_dir, packet, engine_id):
                seen_eng_fb.append(list((packet or {}).get("feedback") or []))
                return super().build_engine(run_dir, packet, engine_id)

        cf_files = _cf_preflight_files(eff_mult=1.0, tag="owner")
        v1_crit = {1: {"critique-domain": [{
            "id": "D-401", "severity": "HIGH", "category": "METHODS", "target_stage": "PLAN",
            "claim": "Add owner stress test.", "fix_requires": "Owner amendment: add DT_owner_v2.",
            "done_when": {"file": "decision_spec.yaml", "contains": "DT_owner_v2"},
        }]}}
        p_v2 = {
            "id": "owner_ratchet_v2", "reason": "Owner steered v2 stress test",
            "motivated_by": {"findings": ["D-401"], "reason": "owner steer"},
            "spec": [{"add": "analysis.decision_tests", "value": {
                "id": "DT_owner_v2", "type": "envelope", "values": [7000.0, 11000.0], "text": "owner v2 test",
            }}],
        }
        settings_doc = {"uncertainty": {"draws": 4, "seed": 1}}
        v2_script = {"spec": sp, "settings": settings_doc, "evidence": ev_entry, "build_engine": cf_files, "critics": {}}
        v1_script = {
            "spec": sp, "settings": settings_doc, "evidence": ev_entry, "build_engine": cf_files,
            "critics": v1_crit, "draft_amendment": p_v2, "child_script": v2_script,
            "threads": {"redteam_alt_structure": lambda tid, _q, _rd, _pkt: (
                seen_rt_thread.append(tid) or {"summary": "redteam stress checked", "recommendations": ["add DT_owner_v2"]}
            )},
        }

        backend = _OwnerBackend()
        SM.init_run(par, "Owner lifecycle?", max_rounds=2, signoff="owner", budget_usd=60.0,
                    derived_inputs=False, engine_unsandboxed=dev_un)
        T = _OwnerTasks(v1_script)

        # 1. Start -> pauses at SIGN
        s1 = SM.run_v2("Owner lifecycle?", par, T, max_rounds=2, signoff="owner", budget_usd=60.0,
                       log=lambda *_: None, backend=backend, cross_engine_check=False, engine_unsandboxed=dev_un)
        if s1 != "paused:awaiting_signoff" or GC.inspect_run(par)["pause_gate"] != "SIGN":
            return "fail", f"expected pause at SIGN: s1={s1!r}"

        # 2. Steer SIGN -> revise -> SPEC -> EVIDENCE -> pauses at SIGN again
        GC.steer_gate(par, gate="SIGN", action="revise", note="Check horizon clarity")
        s2 = SM.run_v2("Owner lifecycle?", par, T, max_rounds=2, signoff="owner", budget_usd=60.0,
                       log=lambda *_: None, backend=backend, cross_engine_check=False, engine_unsandboxed=dev_un)
        if s2 != "paused:awaiting_signoff" or len(seen_spec_fb) < 2 or not any("Check horizon clarity" in x for x in seen_spec_fb[1]):
            return "fail", f"SIGN revise did not bounce with owner feedback: s2={s2!r}, fb={seen_spec_fb}"

        # 3. Approve SIGN -> builds/admits/reviews engine -> pauses at ENGINE_SIGN
        GC.approve_gate(par, gate="SIGN", note="owner signs spec")
        s3 = SM.run_v2("Owner lifecycle?", par, T, max_rounds=2, signoff="owner", budget_usd=60.0,
                       log=lambda *_: None, backend=backend, cross_engine_check=False, engine_unsandboxed=dev_un)
        if s3 != "paused:awaiting_engine_signoff" or GC.inspect_run(par)["pause_gate"] != "ENGINE_SIGN":
            return "fail", f"expected pause at ENGINE_SIGN: s3={s3!r}"

        # 4. Steer ENGINE_SIGN -> revise -> rebuilds engine -> pauses at ENGINE_SIGN
        GC.steer_gate(par, gate="ENGINE_SIGN", action="revise", note="Verify hazard scaling")
        s4 = SM.run_v2("Owner lifecycle?", par, T, max_rounds=2, signoff="owner", budget_usd=60.0,
                       log=lambda *_: None, backend=backend, cross_engine_check=False, engine_unsandboxed=dev_un)
        if s4 != "paused:awaiting_engine_signoff" or len(seen_eng_fb) < 2 or not any("Verify hazard scaling" in x for x in seen_eng_fb[1]):
            return "fail", f"ENGINE_SIGN revise did not rebuild with feedback: s4={s4!r}, fb={seen_eng_fb}"

        # 5. Approve ENGINE_SIGN -> ANALYZE -> CRITIQUE -> GATE -> pauses at OWNER_DECISION
        GC.approve_gate(par, gate="ENGINE_SIGN", note="owner signs engine")
        s5 = SM.run_v2("Owner lifecycle?", par, T, max_rounds=2, signoff="owner", budget_usd=60.0,
                       log=lambda *_: None, backend=backend, cross_engine_check=False, engine_unsandboxed=dev_un)
        if s5 != "paused:awaiting_scope_signoff" or GC.inspect_run(par)["pause_gate"] != "OWNER_DECISION":
            return "fail", f"expected pause at OWNER_DECISION: s5={s5!r}"

        # 6. Steer OWNER_DECISION -> ratchet with redteam thread -> spawns v2, v2 pauses at SIGN, active_verified stays v1!
        # On hosts without bwrap (local macOS dev_un), resuming a signed BuiltEngine past ENGINE_CHOICE
        # hits EngineUnsandboxed inside evidence_gate; Linux CI runs 100% real sandboxed evidence_gate.
        orig_eg = SM.evidence_gate
        if dev_un:
            SM.evidence_gate = lambda rd_, engine=None, signoff=None: [
                m for m in orig_eg(rd_, engine=engine, signoff=signoff)
                if "EngineUnsandboxed" not in str(m)
            ]
        try:
            GC.steer_gate(par, gate="OWNER_DECISION", action="ratchet", note="Run redteam stress test in v2",
                          requested_threads=["redteam_alt_structure"])
            s6 = SM.run_v2("Owner lifecycle?", par, T, max_rounds=2, signoff="owner", budget_usd=60.0,
                           log=lambda *_: None, backend=backend, cross_engine_check=False, engine_unsandboxed=dev_un)
            v2_dir = f"{par}.amend1"
            man_mid = json.load(open(os.path.join(par, SM.RATCHET_MANIFEST), encoding="utf-8"))
            if (s6 != "paused:awaiting_signoff" or not os.path.isdir(v2_dir)
                    or seen_rt_thread != ["redteam_alt_structure"]
                    or os.path.realpath(str(man_mid.get("active_verified") or "")) != os.path.realpath(par)):
                return "fail", f"OWNER_DECISION ratchet pause failed: s6={s6!r}, rt={seen_rt_thread}, man={man_mid}"

            # 7. Approve v2 SIGN -> carries over verified engine (0 rebuilds!) -> pauses at v2 ENGINE_SIGN
            GC.approve_gate(v2_dir, gate="SIGN", note="owner signs v2 spec")
            s7 = SM.run_v2("Owner lifecycle?", par, T, max_rounds=2, signoff="owner", budget_usd=60.0,
                           log=lambda *_: None, backend=backend, cross_engine_check=False, engine_unsandboxed=dev_un)
            if s7 != "paused:awaiting_engine_signoff":
                return "fail", f"expected v2 carryover pause at ENGINE_SIGN: s7={s7!r}"

            # 8. Approve v2 ENGINE_SIGN -> v2 completes -> promotes active_verified = v2!
            GC.approve_gate(v2_dir, gate="ENGINE_SIGN", note="owner signs v2 carried engine")
            s8 = SM.run_v2("Owner lifecycle?", par, T, max_rounds=2, signoff="owner", budget_usd=60.0,
                           log=lambda *_: None, backend=backend, cross_engine_check=False, engine_unsandboxed=dev_un)
        finally:
            SM.evidence_gate = orig_eg
        man_end = json.load(open(os.path.join(par, SM.RATCHET_MANIFEST), encoding="utf-8"))
        v2_builds = [c for ct in T.child_tasks for c in ct.calls if c.startswith("build_engine")]
        hist_lines = SIO.read_nofollow(par, GC.STEER_HISTORY_REL)[0].decode("utf-8").splitlines()
        if (s8 not in ("completed", "completed_scope_declared")
                or v2_builds
                or len(hist_lines) != 3
                or os.path.realpath(str(man_end.get("active_verified") or "")) != os.path.realpath(v2_dir)):
            return "fail", (
                f"v2 owner promotion failed: s8={s8!r}, v2_builds={v2_builds}, "
                f"steer_history={len(hist_lines)}, active_verified={man_end.get('active_verified')!r}"
            )
    return "pass", "full 3-gate owner lifecycle (SIGN/ENGINE_SIGN revise+approve, OWNER_DECISION ratchet+thread+carryover -> v2 promoted)"


def _case_full_stack_built_cea_departure_canary() -> tuple[str, str]:
    """PR 19 production-shape $0 canary: real BuiltEngine x standalone CEA (6 strategies incl. coincident pair) x
    unrepeated consequence_costs outcome x out-of-band trial with signed engine_departures + decision_test x
    O(10^6)-scale calibration + low-slope accurate holdout x real figures + contract gate + autonomous_closure."""
    from agents import analysis_backend as AB, stage_machine as SM
    from agents.v2_tasks import StubTasks
    from toolkit.analysis import contract as CT
    from toolkit.engines.built import worker as BWORK
    import yaml as _y

    dev_un = BWORK.engine_sandbox_kind() is None
    with tempfile.TemporaryDirectory() as td:
        SIO.write_nofollow(td, "units.csv", b"id,region,pop,haz\nu1,r0,1000000,0.20\n", atomic=True)
        SIO.write_nofollow(td, "life_table.csv", b"age,remaining\n0,75.0\n50,30.0\n80,8.0\n", atomic=True)
        # O(10^6) national-scale training & gently-sloped 4-point holdout (WAPE < 0.10, constant/slight-drift pred)
        SIO.write_nofollow(
            td, "train_targets.csv",
            b"unit,start,stop,package,observed,exposure\n"
            b"u1,2020,2021,none,181000,1000000\n"
            b"u1,2021,2022,none,182000,1000000\n"
            b"u1,2022,2023,none,180500,1000000\n"
            b"u1,2023,2024,none,181500,1000000\n",
            atomic=True,
        )
        SIO.write_nofollow(
            td, "holdout_targets.csv",
            b"unit,start,stop,package,observed,exposure\n"
            b"u1,2024,2025,none,190000,1000000\n"
            b"u1,2025,2026,none,185000,1000000\n"
            b"u1,2026,2027,none,178000,1000000\n"
            b"u1,2027,2028,none,172000,1000000\n",
            atomic=True,
        )
        build_decl = {
            "id": "pf_cea_canary",
            "kind": "closed_form",
            "why": "Production-shape canary combining built engine, standalone CEA, departures, and calibration",
            "mechanisms": ["custom_coupled_hazard_scaling", "exponential_survival"],
            "request": {
                "stochastic": False,
                "per_capita_invariant_to_N": True,
                "components": {
                    "comp_a": {"values": [0, 1, 2], "absent": 0},
                    "comp_b": {"values": [0, 1], "absent": 0},
                },
                "unit_attributes": {
                    "N": {"type": "continuous", "range": [1000.0, 2000000.0]},
                    "haz": {"type": "continuous", "range": [0.05, 0.5]},
                },
                "outputs": {
                    "per_capita": ["cases", "severe_events"],
                    "windows": {"w0": ["surv"]},
                    "cost_drivers": ["doses_a", "doses_b"],
                },
                "age_groups": ["all"],
                "parameters": [
                    {"name": "eff_a", "value": 0.4, "kind": "fixed", "lo": 0.1, "hi": 0.8, "units": "share", "source": "dossier:E1"},
                    {"name": "eff_b", "value": 0.3, "kind": "fixed", "lo": 0.1, "hi": 0.7, "units": "share", "source": "dossier:E2"},
                ],
                "attribute_binding": {"N": "required", "haz": "required"},
                "decision_inputs": {
                    "comp_a": [{"kind": "parameter", "name": "eff_a", "why": "effect of comp_a"}],
                    "comp_b": [{"kind": "parameter", "name": "eff_b", "why": "effect of comp_b"}],
                },
                "expected_effects": {
                    "comp_a": {"cases": "-", "severe_events": "-", "surv": "+", "doses_a": "+"},
                    "comp_b": {"cases": "-", "severe_events": "-", "surv": "+", "doses_b": "+"},
                    "eff_a": {"cases": "-", "severe_events": "-", "surv": "+"},
                    "eff_b": {"cases": "-", "severe_events": "-", "surv": "+"},
                    "haz": {"cases": "+", "severe_events": "+", "surv": "-"},
                },
                "inert": {"N": {"reason": "per-capita outcomes invariant to N"}},
                "seed_test_setting": {"unit": {"N": 10000.0, "haz": 0.2}},
                "reductions": [
                    {
                        "id": "RED_SURV",
                        "oracle": "constant_hazard_survival",
                        "oracle_args": {"hazard": 0.2, "dt": 1.0},
                        "set": {"comp_a": 0, "comp_b": 0, "eff_a": 0.4, "eff_b": 0.3},
                        "unit": {"N": 10000.0, "haz": 0.2},
                        "horizon": {"start": 0.0, "stop": 1.0, "window": [0.0, 1.0], "windows": {"w0": [0.0, 1.0]}},
                        "compare": {"windows.w0.surv": {"abs": 1e-6}},
                    },
                ],
                "trials": [
                    {
                        "id": "TR_OOB_A",
                        "dossier": "E1",
                        "component": "comp_a",
                        "arms": {"ctrl": {"comp_a": 0, "comp_b": 0}, "trt": {"comp_a": 1, "comp_b": 0}},
                        "setting": {"unit": {"N": 10000.0, "haz": 0.2}},
                        "window": [0.0, 1.0],
                        "estimand_type": "ratio",
                        "estimand_mapping": {"num": "trt", "den": "ctrl", "value": "per_capita.cases.all"},
                        "published": {"lower": 0.20, "upper": 0.30, "level": 0.95},
                    },
                    {
                        "id": "TR_IN_A2",
                        "dossier": "E1",
                        "component": "comp_a",
                        "arms": {"ctrl": {"comp_a": 0, "comp_b": 0}, "trt": {"comp_a": 2, "comp_b": 0}},
                        "setting": {"unit": {"N": 10000.0, "haz": 0.2}},
                        "window": [0.0, 1.0],
                        "estimand_type": "ratio",
                        "estimand_mapping": {"num": "trt", "den": "ctrl", "value": "per_capita.cases.all"},
                        "published": {"lower": 0.45, "upper": 0.70, "level": 0.95},
                    },
                    {
                        "id": "TR_IN_B",
                        "dossier": "E2",
                        "component": "comp_b",
                        "arms": {"ctrl": {"comp_a": 0, "comp_b": 0}, "trt": {"comp_a": 0, "comp_b": 1}},
                        "setting": {"unit": {"N": 10000.0, "haz": 0.2}},
                        "window": [0.0, 1.0],
                        "estimand_type": "ratio",
                        "estimand_mapping": {"num": "trt", "den": "ctrl", "value": "per_capita.cases.all"},
                        "published": {"lower": 0.60, "upper": 0.85, "level": 0.95},
                    },
                ],
                "reference_tolerance": {"abs": 0.02, "rel": 0.04},
            },
        }
        eng_src = (
            "import math\n"
            "from toolkit.engines.contract import EngineCard, Outcomes, ParamSpec\n"
            "class Model:\n"
            "    def describe(self):\n"
            "        return EngineCard(\n"
            "            name='built:pf_cea_canary', version='0.1',\n"
            "            mechanisms=['custom_coupled_hazard_scaling', 'exponential_survival'],\n"
            "            components={'comp_a': [0, 1, 2], 'comp_b': [0, 1]},\n"
            "            unit_attributes={'N': 'pop', 'haz': 'hazard'},\n"
            "            outputs={'per_capita': ['cases', 'severe_events'], 'windows': ['surv'], 'cost_drivers': ['doses_a', 'doses_b']},\n"
            "            age_groups=['all'], valid_ranges={'N': [1000.0, 2000000.0], 'haz': [0.05, 0.5]},\n"
            "        )\n"
            "    def parameters(self):\n"
            "        return [\n"
            "            ParamSpec('eff_a', 0.4, 'fixed', units='share', lo=0.1, hi=0.8, source='dossier:E1'),\n"
            "            ParamSpec('eff_b', 0.3, 'fixed', units='share', lo=0.1, hi=0.7, source='dossier:E2'),\n"
            "        ]\n"
            "    def evaluate(self, params, unit, package, horizon):\n"
            "        w0, w1 = getattr(horizon, 'window', None) or (horizon.start, horizon.stop)\n"
            "        dt = max(float(w1) - float(w0), 1e-6)\n"
            "        haz = float(unit.attributes['haz'])\n"
            "        ea = float(params.get('eff_a', 0.4))\n"
            "        eb = float(params.get('eff_b', 0.3))\n"
            "        ca = int(package.components.get('comp_a', 0))\n"
            "        cb = int(package.components.get('comp_b', 0))\n"
            "        eff_a_lvl = 0.0 if ca == 0 else (ea if ca == 1 else min(0.95, 1.15 * ea))\n"
            "        eff_b_lvl = 0.0 if cb == 0 else eb\n"
            "        h_eff = haz * max(0.05, (1.0 - eff_a_lvl) * (1.0 - eff_b_lvl))\n"
            "        surv = math.exp(-h_eff * dt)\n"
            "        cases = 1.0 - surv\n"
            "        return Outcomes(\n"
            "            per_capita={'cases': {'all': cases}, 'severe_events': {'all': 0.15 * cases}},\n"
            "            windows={'w0': {'surv': surv}},\n"
            "            cost_drivers={'doses_a': float(ca), 'doses_b': float(cb)},\n"
            "        )\n"
        )
        card_src = (
            "name: built:pf_cea_canary\nversion: '0.1'\nkind: closed_form\n"
            "mechanisms:\n  - custom_coupled_hazard_scaling\n  - exponential_survival\n"
            "components:\n  comp_a: [0, 1, 2]\n  comp_b: [0, 1]\n"
            "unit_attributes:\n  N: pop\n  haz: hazard\n"
            "outputs:\n  per_capita: [cases, severe_events]\n  windows: [surv]\n  cost_drivers: [doses_a, doses_b]\n"
            "age_groups: [all]\nvalid_ranges:\n  N: [1000.0, 2000000.0]\n  haz: [0.05, 0.5]\n"
            "benchmarks: []\nassumptions:\n  - canary\nlimitations:\n  - canary\n"
        )
        eng_files = {
            "engine.py": eng_src.encode("utf-8"),
            "card.yaml": card_src.encode("utf-8"),
            "ENGINE_NOTES.md": b"# pf_cea_canary\n\nProduction-shape canary.\n",
        }
        # Deliberately omit severe_events from outcomes_reported to guard Fix #2 (Spec.outcomes() union)
        spec_canary = {
            "schema_version": 1, "question": "Which intervention strategy is cost-effective?",
            "decision_maker": "programme manager", "decision_date": 2026,
            "engine": {"build": build_decl},
            "engine_departures": [
                {"engine": "built:pf_cea_canary", "benchmark": "TR_OOB_A",
                 "reason": "canary departure", "decision_test": "dt_eff_a"},
            ],
            "horizon": {"start": 2020, "stop": 2028},
            "decision_units": {
                "csv": "units.csv", "id": "id", "region": "region",
                "populations": {"all": {"column": "pop", "age_groups": ["all"]}},
                "engine_attributes": {"N": {"column": "pop"}},
            },
            "options": {
                "populations": {"total": "pop"},
                "components": {"comp_a_1": {}, "comp_a_clone": {}, "comp_a_2": {}, "comp_b": {}},
                "packages": {
                    "none": [],
                    "a_low": ["comp_a_1"],
                    "a_low_clone": ["comp_a_clone"],
                    "a_high": ["comp_a_2"],
                    "b_only": ["comp_b"],
                    "combo": ["comp_a_1", "comp_b"],
                },
                "engine_map": {
                    "comp_a_1": {"comp_a": 1},
                    "comp_a_clone": {"comp_a": 1},
                    "comp_a_2": {"comp_a": 2},
                    "comp_b": {"comp_b": 1},
                },
                "prices": {"base_year": "2026", "index": {"2026": 1.0}},
                "cost_items": [
                    {"id": "cost_a1", "component": "comp_a_1", "value": 25.0, "price_year": "2026",
                     "price_rule": "as_published", "basis": "per_outcome", "outcome": "doses_a",
                     "includes": ["delivery"], "payer": "health_system"},
                    {"id": "cost_ac", "component": "comp_a_clone", "value": 25.0, "price_year": "2026",
                     "price_rule": "as_published", "basis": "per_outcome", "outcome": "doses_a",
                     "includes": ["delivery"], "payer": "health_system"},
                    {"id": "cost_a2", "component": "comp_a_2", "value": 30.0, "price_year": "2026",
                     "price_rule": "as_published", "basis": "per_outcome", "outcome": "doses_a",
                     "includes": ["delivery"], "payer": "health_system"},
                    {"id": "cost_b", "component": "comp_b", "value": 18.0, "price_year": "2026",
                     "price_rule": "as_published", "basis": "per_outcome", "outcome": "doses_b",
                     "includes": ["delivery"], "payer": "health_system"},
                ],
            },
            "objective": {"outcome": "cases", "horizon": [2026, 2027], "discounting": "none"},
            "comparator": {"package": "none", "text": "status quo"},
            "outcomes_reported": ["cases"],
            "calibration": {
                "method": "likelihood", "attribute": "haz", "range": [0.05, 0.5], "scale": "linear", "parameters": [],
                "targets": {
                    "csv": "train_targets.csv", "holdout_csv": "holdout_targets.csv",
                    "unit": "unit", "start": "start", "stop": "stop",
                    "package": "package", "observed": "observed", "exposure": "exposure", "outcome": "cases",
                },
            },
            "evidence": {"dossier": "evidence_dossier.yaml"},
            "uncertainty": {
                "draws": 6, "seed": 17,
                "sources": [{"kind": "calibration"}, {"kind": "health_weights"}],
                "excluded": [
                    {"kind": "engine_parameters", "reason": "canary fixed"},
                    {"kind": "costs", "reason": "fixed prices"},
                    {"kind": "emulator", "reason": "direct evaluation"},
                ],
            },
            "analysis": {
                "evaluation": "direct",
                "cost_outputs": {"doses_a": {"cost_driver": "doses_a"}, "doses_b": {"cost_driver": "doses_b"}},
                "decision_tests": [
                    {"id": "dt_eff_a", "type": "parameter_value", "parameter": "eff_a",
                     "values": [0.1, 0.8], "text": "Does varying eff_a change the preferred strategy?"},
                ],
            },
            "cost_effectiveness": {
                "strategies": ["none", "a_low", "a_low_clone", "a_high", "b_only", "combo"],
                "reference": "none",
                "perspectives": ["health_system"],
                "time_horizon": {"start": 2026.0, "stop": 2027.0, "deaths": "window"},
                "payers": {
                    "cost_a1": "health_system",
                    "cost_ac": "health_system",
                    "cost_a2": "health_system",
                    "cost_b": "health_system",
                },
                "discounting": {"costs": {"rate": 0.03}, "health": {"rate": 0.03}, "base_year": 2026, "timing": "uniform_accrual"},
                "health_measure": {
                    "kind": "dalys",
                    "events": {
                        "cases": {"yld": {"weight": 0.05, "duration_years": 0.1, "range": [0.03, 0.07], "source": "canary"}},
                        "severe_events": {"yld": {"weight": 0.4, "duration_years": 0.5, "range": [0.3, 0.5], "source": "canary"}},
                    },
                },
                "consequence_costs": [
                    {"id": "cc_severe", "outcome": "severe_events", "value": 500.0, "price_year": "2026",
                     "price_rule": "as_published", "payer": "health_system", "source": "canary"},
                ],
                "thresholds": [{"id": "wtp_1", "usd_per_unit": 2000.0, "source": "canary"}],
                "prices": [{"id": "p_a", "cost_item": "cost_a1", "role": "negotiated", "range": [5.0, 100.0], "grid": [5.0, 25.0, 100.0]}],
            },
            "deliverable": {"kind": "cost_effectiveness"},
        }
        ev_entries = {
            "parameter:eff_a": {
                "model_value": 0.4, "model_source": "dossier:E1",
                "observations": [{"source": "Study A", "where": "Table 1", "year": 2025,
                                  "sites": 1, "n": 500, "sampling_frame": "general population", "value": 0.4}],
                "comparison": "matches", "chosen": {"value": 0.4, "rule": "fixture"},
            },
            "parameter:eff_b": {
                "model_value": 0.3, "model_source": "dossier:E2",
                "observations": [{"source": "Study B", "where": "Table 2", "year": 2025,
                                  "sites": 1, "n": 500, "sampling_frame": "general population", "value": 0.3}],
                "comparison": "matches", "chosen": {"value": 0.3, "rule": "fixture"},
            },
        }
        st = SM.init_run(
            td, spec_canary["question"], signoff="lead", derived_inputs=False,
            engine_unsandboxed=dev_un, autonomous_closure=True,
        )
        tasks = StubTasks({
            "spec": spec_canary,
            "evidence": ev_entries,
            "build_engine": lambda _rd, _pk, _eid: eng_files,
            "critics": {
                1: {
                    "critique-domain": [{
                        "id": "D-001", "severity": "HIGH",
                        "claim": "Owner scope choice on arm symmetry.",
                        "fix_requires": "Owner amendment: optional arm.",
                        "done_when": [{"judgement": "Owner decides whether to add the optional arm."}],
                    }],
                },
            },
            "manuscript": "Production-shape canary report rendered cleanly.\n",
        })
        logs: list[str] = []
        status = SM.Machine(
            td, tasks, st, backend=AB.backend("toolkit"), log=logs.append, cross_engine_check=False,
        ).run()
        if dev_un:
            # On macOS (no bwrap), BuiltEngine intentionally fails closed at ANALYZE (EngineUnsandboxed),
            # so assert BuiltEngine cleared SPEC->EVIDENCE->SIGN->ENGINE_BUILD->ENGINE_ADMIT(A8 departure)->ENGINE_REVIEW->ENGINE_SIGN,
            # and verify the full standalone CEA + unrepeated outcome + O(10^6) calibration + autonomous_closure path via ToyEngine.
            end_st = SM.load_state(td)
            hist_edges = {(h.get("from"), h.get("to")) for h in (end_st.history or []) if h.get("from") and h.get("to")}
            req_edges = {
                ("ENGINE_BUILD", "ENGINE_ADMIT"),
                ("ENGINE_ADMIT", "ENGINE_REVIEW"),
                ("ENGINE_REVIEW", "ENGINE_SIGN"),
                ("ENGINE_SIGN", "ANALYZE"),
            }
            if not req_edges.issubset(hist_edges):
                return "fail", f"BuiltEngine macOS path missed stages: got={sorted(hist_edges)}, status={status!r}"
            from toolkit.spec import cea as CEASPEC
            with tempfile.TemporaryDirectory() as td_cea:
                raw_c = CEASPEC.toy_cea_spec(td_cea, standalone=True)
                raw_c["decision_units"].pop("engine_attributes", None)
                raw_c["objective"]["outcome"] = "dalys"
                raw_c["outcomes_reported"] = ["dalys"]  # cases ONLY in cost_effectiveness!
                raw_c["options"]["components"] = {"a": {}, "b": {}}
                raw_c["options"]["packages"] = {
                    "none": [], "a1": ["a"], "a1_clone": ["a"], "b1": ["b"], "ab1": ["a", "b"], "ab2": ["a", "b"],
                }
                raw_c["cost_effectiveness"]["strategies"] = ["none", "a1", "a1_clone", "b1", "ab1", "ab2"]
                raw_c["analysis"]["decision_tests"] = [
                    {"id": "dt_eff_a", "type": "parameter_value", "parameter": "eff_a",
                     "values": [0.1, 0.9], "text": "Does varying eff_a change the preferred strategy?"},
                ]
                SIO.write_nofollow(
                    td_cea, "train_targets.csv",
                    b"unit,start,stop,package,observed,exposure\n"
                    b"u1,2026,2027,none,240000,1000000\n"
                    b"u1,2027,2028,none,242000,1000000\n"
                    b"u1,2028,2029,none,241000,1000000\n"
                    b"u1,2029,2030,none,243000,1000000\n",
                    atomic=True,
                )
                SIO.write_nofollow(
                    td_cea, "holdout_targets.csv",
                    b"unit,start,stop,package,observed,exposure\n"
                    b"u1,2030,2031,none,255000,1000000\n"
                    b"u1,2031,2032,none,248000,1000000\n"
                    b"u1,2032,2033,none,238000,1000000\n"
                    b"u1,2033,2034,none,229000,1000000\n",
                    atomic=True,
                )
                raw_c["horizon"] = {"start": 2026, "stop": 2034}
                raw_c["calibration"] = {
                    "method": "likelihood", "attribute": "x", "range": [-4.0, 4.0], "scale": "linear", "parameters": [],
                    "targets": {"csv": "train_targets.csv", "holdout_csv": "holdout_targets.csv",
                                "unit": "unit", "start": "start", "stop": "stop",
                                "package": "package", "observed": "observed", "exposure": "exposure", "outcome": "cases"},
                }
                raw_c["uncertainty"] = {
                    "draws": 6, "seed": 17, "sources": [{"kind": "calibration"}, {"kind": "health_weights"}],
                    "excluded": [
                        {"kind": "engine_parameters", "reason": "canary fixed"},
                        {"parameter": "synergy", "reason": "canary fixed"},
                        {"kind": "costs", "reason": "fixed prices"},
                        {"kind": "emulator", "reason": "direct evaluation"},
                    ],
                }
                st_c = SM.init_run(
                    td_cea, "Which strategy is cost-effective?", signoff="lead", derived_inputs=False,
                    autonomous_closure=True,
                )
                tasks_c = StubTasks({
                    "spec": raw_c,
                    "critics": {1: {"critique-domain": [{
                        "id": "D-001", "severity": "HIGH",
                        "claim": "Owner scope choice.", "fix_requires": "Owner amendment: optional arm.",
                        "done_when": [{"judgement": "Owner decides whether to add the optional arm."}],
                    }]}},
                    "manuscript": "Standalone CEA canary report.\n",
                })
                st_c_end = SM.Machine(
                    td_cea, tasks_c, st_c, backend=AB.backend("toolkit"), log=lambda *_: None, cross_engine_check=False,
                ).run()
                gf_c = CT.gate_findings(td_cea)
                ce_c = _y.safe_load(open(os.path.join(td_cea, "analysis", "cost_effectiveness.yaml"), encoding="utf-8")) or {}
                hs_c = (((ce_c.get("data") or {}).get("perspectives") or {}).get("health_system") or {}).get("strategies") or {}
                conseq_c = float((hs_c.get("none") or {}).get("cost", 0.0)) > 0.0
                cfit_c = _y.safe_load(open(os.path.join(td_cea, "analysis", "calibration_fit.yaml"), encoding="utf-8")) or {}
                tr_rc = ((cfit_c.get("data") or {}).get("train") or {}).get("pearson_r")
                dt_c = _y.safe_load(open(os.path.join(td_cea, "models", "decision_tests", "dt_eff_a.yaml"), encoding="utf-8")) or {}
                figs_c = all(os.path.isfile(os.path.join(td_cea, "figures", fn)) for fn in ("ce_frontier.png", "ce_plane.png", "ceac.png"))
                rep_c = os.path.isfile(os.path.join(td_cea, "report.md"))
                if not (st_c_end == "completed_scope_declared" and gf_c == [] and conseq_c
                        and tr_rc is None and dt_c.get("status") == "run" and figs_c and rep_c):
                    return "fail", (
                        f"macOS CEA canary failed: status={st_c_end!r}, gf={[f.get('kind') for f in gf_c]}, "
                        f"conseq={conseq_c}, tr_r={tr_rc!r}, dt_st={dt_c.get('status')!r}, figs={figs_c}, rep={rep_c}"
                    )
            return "pass", (
                "full-stack canary (dev macOS split: BuiltEngine A8-departure->ENGINE_SIGN + "
                "CEA(6)/unrepeated-outcome/O(10^6)-cal/autonomous_closure -> completed_scope_declared, 0 contract findings)"
            )
        ce_p = os.path.join(td, "analysis", "cost_effectiveness.yaml")
        cfit_p = os.path.join(td, "analysis", "calibration_fit.yaml")
        if not os.path.isfile(ce_p) or not os.path.isfile(cfit_p):
            end_st = SM.load_state(td)
            return "fail", (
                f"full-stack canary missing analysis artifacts: status={status!r}, stage={end_st.stage!r}, "
                f"ce={os.path.isfile(ce_p)}, cfit={os.path.isfile(cfit_p)}, tail={logs[-10:]}"
            )
        gf = CT.gate_findings(td)
        dep_f = CT.departure_findings(td)
        ce_art = _y.safe_load(open(ce_p, encoding="utf-8")) or {}
        hs_strats = (((ce_art.get("data") or {}).get("perspectives") or {}).get("health_system") or {}).get("strategies") or {}
        # "none" has zero programme cost items, so positive total cost proves unrepeated "severe_events" consequence cost was extracted!
        conseq_ok = float((hs_strats.get("none") or {}).get("cost", 0.0)) > 0.0
        cfit_art = _y.safe_load(open(cfit_p, encoding="utf-8")) or {}
        tr_r = ((cfit_art.get("data") or {}).get("train") or {}).get("pearson_r")
        has_figs = all(os.path.isfile(os.path.join(td, "figures", fn)) for fn in ("ce_frontier.png", "ce_plane.png", "ceac.png"))
        has_rep = os.path.isfile(os.path.join(td, "report.md"))
        if not (status == "completed_scope_declared" and gf == [] and dep_f == [] and conseq_ok and tr_r is None and has_figs and has_rep):
            return "fail", (
                f"full-stack canary failed: status={status!r}, gf={[f.get('kind') for f in gf]}, "
                f"dep_f={dep_f}, conseq_ok={conseq_ok}, tr_r={tr_r!r}, has_figs={has_figs}, has_rep={has_rep}, tail={logs[-6:]}"
            )
    return "pass", (
        f"full-stack BuiltEngine(bwrap) x CEA(6) x departure x unrepeated-outcome x O(10^6)-cal canary -> {status!r} "
        "(0 contract findings, 0 departure findings, non-zero consequence costs)"
    )


def _case_joint_cal_multihorizon_budget_cea_canary() -> tuple[str, str]:
    """PR 20 end-to-end canary: multi-age-group (g0, g1) BuiltEngine x global-only (attribute=None)
    multi-outcome/age-band/mixed-likelihood (poisson + binomial + normal + windows.w0.surv_index)
    posterior calibration with holdout x standalone CEA with primary + secondary reporting_horizons,
    auto 2D price_surfaces + CSV, mechanistic brentq budget_envelopes.uptake_control, upgraded figures
    (price_surface.png + budget_frontier.png), deliverables audit, export_bundle --verify, and 0 findings."""
    import math
    import yaml as _y
    from agents import analysis_backend as AB
    from agents import stage_machine as SM
    from agents.v2_tasks import StubTasks
    from toolkit.analysis import contract as CT
    from toolkit.analysis import export_bundle as EB
    from toolkit.engines.built import worker as BWORK
    from toolkit.spec import deliverables as DELIV

    dev_un = BWORK.engine_sandbox_kind() is None
    with tempfile.TemporaryDirectory() as td:
        # 2 units with 40% g0 / 60% g1 age split and distinct baseline hazard multipliers
        SIO.write_nofollow(
            td, "units.csv",
            b"id,region,pop_g0,pop_g1,pop,haz_mult\n"
            b"u1,r1,4000,6000,10000,1.0\n"
            b"u2,r2,4000,6000,10000,1.4\n",
            atomic=True,
        )
        # Generate exact synthetic targets at true (base_rate=0.18, age_ratio=0.55) across 4 distinct streams:
        #   1) cases | g0 | poisson (exposure=4000)
        #   2) cases | g1 | poisson (exposure=6000)
        #   3) severe_events | g0;g1 | binomial (exposure=10000)
        #   4) windows.w0.surv_index | all | normal (se=0.02, weight=1.5)
        br_true, ar_true = 0.18, 0.55
        tr_lines = ["unit,start,stop,package,observed,exposure,outcome,age_group,likelihood,se,weight"]
        ho_lines = ["unit,start,stop,package,observed,exposure,outcome,age_group,likelihood,se,weight"]
        for uid, hm in (("u1", 1.0), ("u2", 1.4)):
            h0 = br_true * hm
            h1 = br_true * ar_true * hm
            c0 = 1.0 - math.exp(-h0)
            c1 = 1.0 - math.exp(-h1)
            sev_mix = 0.4 * (0.20 * c0) + 0.6 * (0.05 * c1)
            surv0 = math.exp(-h0)
            for yr_idx, (t0, t1, dst) in enumerate(((2022, 2023, tr_lines), (2023, 2024, tr_lines),
                                                    (2024, 2025, tr_lines), (2025, 2026, ho_lines))):
                jit = 1.0 + (0.008 * ((yr_idx % 3) - 1))
                dst.append(f"{uid},{t0},{t1},none,{round(4000 * c0 * jit)},4000,cases,g0,poisson,,1.0")
                dst.append(f"{uid},{t0},{t1},none,{round(6000 * c1 * jit)},6000,cases,g1,poisson,,1.0")
                dst.append(f"{uid},{t0},{t1},none,{round(10000 * sev_mix * jit)},10000,severe_events,g0;g1,binomial,,1.0")
                dst.append(f"{uid},{t0},{t1},none,{surv0 * jit:.6f},1,windows.w0.surv_index,all,normal,0.02,1.5")
        SIO.write_nofollow(td, "train_targets.csv", ("\n".join(tr_lines) + "\n").encode("utf-8"), atomic=True)
        SIO.write_nofollow(td, "holdout_targets.csv", ("\n".join(ho_lines) + "\n").encode("utf-8"), atomic=True)

        build_decl = {
            "id": "pf_pr20_canary",
            "kind": "closed_form",
            "why": "PR 20 multi-age-band, multi-stream calibration + multi-horizon & mechanistic uptake budget CEA canary.",
            "mechanisms": [
                "age_stratified_hazard_ratio",
                "mechanistic_uptake_saturation",
                "exponential_survival",
            ],
            "request": {
                "stochastic": False,
                "per_capita_invariant_to_N": True,
                "age_groups": ["g0", "g1"],
                "components": {
                    "comp_a": {"values": [0, 1], "absent": 0},
                    "comp_b": {"values": [0, 1], "absent": 0},
                },
                "unit_attributes": {
                    "N": {"type": "continuous", "range": [1000.0, 2000000.0]},
                    "haz_mult": {"type": "continuous", "range": [0.5, 2.5]},
                },
                "outputs": {
                    "per_capita": ["cases", "severe_events"],
                    "windows": {"w0": ["surv_index"]},
                    "cost_drivers": ["doses_a", "doses_b"],
                },
                "parameters": [
                    {"name": "base_rate", "value": 0.20, "kind": "calibrated", "lo": 0.05, "hi": 0.35,
                     "units": "per_year", "source": "dossier:E0"},
                    {"name": "age_ratio", "value": 0.50, "kind": "calibrated", "lo": 0.20, "hi": 1.00,
                     "units": "ratio", "source": "dossier:E0"},
                    {"name": "eff_a", "value": 0.45, "kind": "fixed", "lo": 0.20, "hi": 0.80,
                     "units": "share", "source": "dossier:E1"},
                    {"name": "eff_b", "value": 0.30, "kind": "fixed", "lo": 0.10, "hi": 0.70,
                     "units": "share", "source": "dossier:E2"},
                    {"name": "uptake_a", "value": 1.0, "kind": "fixed", "lo": 0.0, "hi": 1.0,
                     "units": "share", "source": "dossier:E3"},
                    {"name": "uptake_b", "value": 1.0, "kind": "fixed", "lo": 0.0, "hi": 1.0,
                     "units": "share", "source": "dossier:E3"},
                ],
                "attribute_binding": {"N": "required", "haz_mult": "required"},
                "decision_inputs": {
                    "comp_a": [{"kind": "parameter", "name": "eff_a", "why": "effect of comp_a"}],
                    "comp_b": [{"kind": "parameter", "name": "eff_b", "why": "effect of comp_b"}],
                },
                "expected_effects": {
                    "comp_a": {"cases": "-", "severe_events": "-", "surv_index": "+", "doses_a": "+"},
                    "comp_b": {"cases": "-", "severe_events": "-", "surv_index": "+", "doses_b": "+"},
                    "base_rate": {"cases": "+", "severe_events": "+", "surv_index": "-"},
                    "age_ratio": {"cases": "+", "severe_events": "+"},
                    "eff_a": {"cases": "-", "severe_events": "-", "surv_index": "+"},
                    "eff_b": {"cases": "-", "severe_events": "-", "surv_index": "+"},
                    "uptake_a": {"cases": "-", "severe_events": "-", "surv_index": "+", "doses_a": "+"},
                    "uptake_b": {"cases": "-", "severe_events": "-", "surv_index": "+", "doses_b": "+"},
                    "haz_mult": {"cases": "+", "severe_events": "+", "surv_index": "-"},
                },
                "inert": {"N": {"reason": "per-capita outcomes invariant to N"}},
                "seed_test_setting": {"unit": {"N": 10000.0, "haz_mult": 1.0}},
                "reductions": [
                    {
                        "id": "RED_SURV",
                        "oracle": "constant_hazard_survival",
                        "oracle_args": {"hazard": 0.2, "dt": 1.0},
                        "set": {"comp_a": 0, "comp_b": 0, "base_rate": 0.2, "age_ratio": 0.5,
                                "eff_a": 0.45, "eff_b": 0.30, "uptake_a": 1.0, "uptake_b": 1.0},
                        "unit": {"N": 10000.0, "haz_mult": 1.0},
                        "horizon": {"start": 0.0, "stop": 1.0, "window": [0.0, 1.0], "windows": {"w0": [0.0, 1.0]}},
                        "compare": {"windows.w0.surv_index": {"abs": 1e-6}},
                    },
                ],
                "trials": [
                    {
                        "id": "TR_A", "dossier": "E1", "component": "comp_a",
                        "arms": {"ctrl": {"comp_a": 0, "comp_b": 0}, "trt": {"comp_a": 1, "comp_b": 0}},
                        "setting": {"unit": {"N": 10000.0, "haz_mult": 1.0}},
                        "window": [0.0, 1.0], "estimand_type": "ratio",
                        "estimand_mapping": {"num": "trt", "den": "ctrl", "value": "per_capita.cases.g0"},
                        "published": {"lower": 0.45, "upper": 0.70, "level": 0.95},
                    },
                    {
                        "id": "TR_B", "dossier": "E2", "component": "comp_b",
                        "arms": {"ctrl": {"comp_a": 0, "comp_b": 0}, "trt": {"comp_a": 0, "comp_b": 1}},
                        "setting": {"unit": {"N": 10000.0, "haz_mult": 1.0}},
                        "window": [0.0, 1.0], "estimand_type": "ratio",
                        "estimand_mapping": {"num": "trt", "den": "ctrl", "value": "per_capita.cases.g0"},
                        "published": {"lower": 0.60, "upper": 0.85, "level": 0.95},
                    },
                ],
                "reference_tolerance": {"abs": 0.02, "rel": 0.04},
            },
        }
        eng_src = (
            "import math\n"
            "from toolkit.engines.contract import EngineCard, Outcomes, ParamSpec\n"
            "class Model:\n"
            "    def describe(self):\n"
            "        return EngineCard(\n"
            "            name='built:pf_pr20_canary', version='0.1',\n"
            "            mechanisms=['age_stratified_hazard_ratio', 'mechanistic_uptake_saturation', 'exponential_survival'],\n"
            "            components={'comp_a': [0, 1], 'comp_b': [0, 1]},\n"
            "            unit_attributes={'N': 'pop', 'haz_mult': 'baseline hazard multiplier'},\n"
            "            outputs={'per_capita': ['cases', 'severe_events'], 'windows': ['surv_index'], 'cost_drivers': ['doses_a', 'doses_b']},\n"
            "            age_groups=['g0', 'g1'], valid_ranges={'N': [1000.0, 2000000.0], 'haz_mult': [0.5, 2.5]},\n"
            "        )\n"
            "    def parameters(self):\n"
            "        return [\n"
            "            ParamSpec('base_rate', 0.20, 'calibrated', units='per_year', lo=0.05, hi=0.35, source='dossier:E0'),\n"
            "            ParamSpec('age_ratio', 0.50, 'calibrated', units='ratio', lo=0.20, hi=1.00, source='dossier:E0'),\n"
            "            ParamSpec('eff_a', 0.45, 'fixed', units='share', lo=0.20, hi=0.80, source='dossier:E1'),\n"
            "            ParamSpec('eff_b', 0.30, 'fixed', units='share', lo=0.10, hi=0.70, source='dossier:E2'),\n"
            "            ParamSpec('uptake_a', 1.0, 'fixed', units='share', lo=0.0, hi=1.0, source='dossier:E3'),\n"
            "            ParamSpec('uptake_b', 1.0, 'fixed', units='share', lo=0.0, hi=1.0, source='dossier:E3'),\n"
            "        ]\n"
            "    def evaluate(self, params, unit, package, horizon):\n"
            "        w0, w1 = getattr(horizon, 'window', None) or (horizon.start, horizon.stop)\n"
            "        dt = max(float(w1) - float(w0), 1e-6)\n"
            "        hm = float(unit.attributes['haz_mult'])\n"
            "        br = float(params.get('base_rate', 0.20))\n"
            "        ar = float(params.get('age_ratio', 0.50))\n"
            "        ea = float(params.get('eff_a', 0.45))\n"
            "        eb = float(params.get('eff_b', 0.30))\n"
            "        ua = max(0.0, min(1.0, float(params.get('uptake_a', 1.0))))\n"
            "        ub = max(0.0, min(1.0, float(params.get('uptake_b', 1.0))))\n"
            "        ca = int(package.components.get('comp_a', 0))\n"
            "        cb = int(package.components.get('comp_b', 0))\n"
            "        red = max(0.05, (1.0 - (ea * ua if ca else 0.0)) * (1.0 - (eb * ub if cb else 0.0)))\n"
            "        h0 = br * hm * red\n"
            "        h1 = br * ar * hm * red\n"
            "        c0 = 1.0 - math.exp(-h0 * dt)\n"
            "        c1 = 1.0 - math.exp(-h1 * dt)\n"
            "        surv0 = math.exp(-h0 * dt)\n"
            "        return Outcomes(\n"
            "            per_capita={'cases': {'g0': c0, 'g1': c1}, 'severe_events': {'g0': 0.20 * c0, 'g1': 0.05 * c1}},\n"
            "            windows={'w0': {'surv_index': surv0}},\n"
            "            cost_drivers={'doses_a': float(ca) * ua * dt, 'doses_b': float(cb) * ub * dt},\n"
            "            meta={'age_shares': {'g0': 0.4, 'g1': 0.6}},\n"
            "        )\n"
        )
        card_src = (
            "name: built:pf_pr20_canary\nversion: '0.1'\nkind: closed_form\n"
            "mechanisms:\n  - age_stratified_hazard_ratio\n  - mechanistic_uptake_saturation\n  - exponential_survival\n"
            "components:\n  comp_a: [0, 1]\n  comp_b: [0, 1]\n"
            "unit_attributes:\n  N: pop\n  haz_mult: baseline hazard multiplier\n"
            "outputs:\n  per_capita: [cases, severe_events]\n  windows: [surv_index]\n  cost_drivers: [doses_a, doses_b]\n"
            "age_groups: [g0, g1]\nvalid_ranges:\n  N: [1000.0, 2000000.0]\n  haz_mult: [0.5, 2.5]\n"
            "benchmarks: []\nassumptions:\n  - pr20 canary\nlimitations:\n  - pr20 canary\n"
        )
        eng_files = {
            "engine.py": eng_src.encode("utf-8"),
            "card.yaml": card_src.encode("utf-8"),
            "ENGINE_NOTES.md": b"# pf_pr20_canary\n\nPR 20 canary engine.\n",
        }

        spec_pr20 = {
            "schema_version": 1,
            "question": "Compare strategies across 3-yr fiscal and 10-yr horizons, 2D prices, and fixed budget caps.",
            "decision_maker": "programme director",
            "decision_date": 2026,
            "engine": {"build": build_decl},
            "horizon": {"start": 2022, "stop": 2036},
            "decision_units": {
                "csv": "units.csv", "id": "id", "region": "region",
                "populations": {
                    "g0": {"column": "pop_g0", "age_groups": ["g0"]},
                    "g1": {"column": "pop_g1", "age_groups": ["g1"]},
                },
                "engine_attributes": {"N": {"column": "pop"}, "haz_mult": {"column": "haz_mult"}},
            },
            "options": {
                "populations": {"total": "pop"},
                "components": {"comp_a": {}, "comp_b": {}},
                "packages": {"none": [], "arm_a": ["comp_a"], "arm_b": ["comp_b"], "combo": ["comp_a", "comp_b"]},
                "engine_map": {"comp_a": {"comp_a": 1}, "comp_b": {"comp_b": 1}},
                "prices": {"base_year": "2026", "index": {"2026": 1.0}},
                "cost_items": [
                    {"id": "cost_a", "component": "comp_a", "value": 8.0, "price_year": "2026",
                     "price_rule": "as_published", "basis": "per_outcome", "outcome": "doses_a",
                     "includes": ["delivery"], "payer": "health_system"},
                    {"id": "cost_b", "component": "comp_b", "value": 5.0, "price_year": "2026",
                     "price_rule": "as_published", "basis": "per_outcome", "outcome": "doses_b",
                     "includes": ["delivery"], "payer": "health_system"},
                ],
            },
            "objective": {"outcome": "cases", "horizon": [2026, 2036], "discounting": "none"},
            "comparator": {"package": "none", "text": "status quo"},
            "outcomes_reported": ["cases", "severe_events"],
            "calibration": {
                "method": "posterior",
                "parameters": ["base_rate", "age_ratio"],
                "observation": {"model": "mixed"},
                "priors": {
                    "base_rate": {"dist": "uniform", "range": [0.05, 0.35], "source": "canary"},
                    "age_ratio": {"dist": "uniform", "range": [0.20, 1.00], "source": "canary"},
                },
                "seed": 19,
                "targets": {
                    "csv": "train_targets.csv", "holdout_csv": "holdout_targets.csv",
                    "unit": "unit", "start": "start", "stop": "stop", "package": "package",
                    "observed": "observed", "exposure": "exposure", "outcome": "outcome",
                    "age_group": "age_group", "likelihood": "likelihood", "se": "se", "weight": "weight",
                },
            },
            "evidence": {"dossier": "evidence_dossier.yaml"},
            "uncertainty": {
                "draws": 6, "seed": 23,
                "sources": [{"kind": "calibration"}, {"kind": "health_weights"}],
                "excluded": [
                    {"kind": "engine_parameters", "reason": "canary fixed"},
                    {"kind": "costs", "reason": "fixed prices"},
                    {"kind": "emulator", "reason": "direct evaluation"},
                ],
            },
            "analysis": {
                "evaluation": "direct",
                "cost_outputs": {"doses_a": {"cost_driver": "doses_a"}, "doses_b": {"cost_driver": "doses_b"}},
                "decision_tests": [
                    {"id": "dt_eff_a", "type": "parameter_value", "parameter": "eff_a",
                     "values": [0.25, 0.75], "text": "Does varying eff_a change the preferred strategy?"},
                ],
            },
            "cost_effectiveness": {
                "strategies": ["none", "arm_a", "arm_b", "combo"],
                "reference": "none",
                "perspectives": ["health_system"],
                "time_horizon": {"start": 2026.0, "stop": 2036.0, "deaths": "window"},
                "reporting_horizons": [
                    {"id": "fiscal_3yr", "start": 2026.0, "stop": 2029.0, "deaths": "window"},
                ],
                "payers": {"cost_a": "health_system", "cost_b": "health_system"},
                "discounting": {"costs": {"rate": 0.03}, "health": {"rate": 0.03}, "base_year": 2026, "timing": "uniform_accrual"},
                "health_measure": {
                    "kind": "dalys",
                    "events": {
                        "cases": {"yld": {"weight": 0.05, "duration_years": 0.1, "range": [0.03, 0.07], "source": "canary"}},
                        "severe_events": {"yld": {"weight": 0.4, "duration_years": 0.5, "range": [0.3, 0.5], "source": "canary"}},
                    },
                },
                "consequence_costs": [
                    {"id": "cc_sev", "outcome": "severe_events", "value": 400.0, "price_year": "2026",
                     "price_rule": "as_published", "payer": "health_system", "source": "canary"},
                ],
                "thresholds": [
                    {"id": "wtp_low", "usd_per_unit": 1000.0, "source": "canary"},
                    {"id": "wtp_high", "usd_per_unit": 5000.0, "source": "canary"},
                ],
                "prices": [
                    {"id": "p_a", "cost_item": "cost_a", "role": "negotiated", "range": [2.0, 20.0], "grid": [2.0, 8.0, 20.0]},
                    {"id": "p_b", "cost_item": "cost_b", "role": "negotiated", "range": [1.0, 15.0], "grid": [1.0, 5.0, 15.0]},
                ],
                "budget_envelopes": {
                    "horizon_id": "fiscal_3yr",
                    "basis": "gross_program",
                    "period": "horizon",
                    "envelopes": [
                        {"id": "cap_tight", "usd": 120000.0},
                        {"id": "cap_wide", "usd": 600000.0},
                    ],
                    "uptake_control": {
                        "arm_a": {"parameter": "uptake_a", "bounds": [0.0, 1.0]},
                        "arm_b": {"parameter": "uptake_b", "bounds": [0.0, 1.0]},
                    },
                },
            },
            "deliverable": {"kind": "cost_effectiveness"},
        }
        deliv_doc = {
            "deliverables": [
                {"id": "d_h3", "kind": "horizon", "description": "3-year fiscal horizon",
                 "spec_ref": "cost_effectiveness.reporting_horizons[id=fiscal_3yr]"},
                {"id": "d_be", "kind": "budget_impact", "description": "Fixed budget envelopes",
                 "spec_ref": "cost_effectiveness.budget_envelopes"},
                {"id": "d_ps", "kind": "price_surface", "description": "Auto 2D price surface",
                 "spec_ref": "cost_effectiveness.prices[id=p_a]"},
            ],
        }
        SIO.write_nofollow(td, "deliverables.yaml", _y.safe_dump(deliv_doc, sort_keys=False).encode("utf-8"), atomic=True)

        ev_entries = {
            "parameter:eff_a": {
                "model_value": 0.45, "model_source": "dossier:E1",
                "observations": [{"source": "Study A", "where": "Table 1", "year": 2025,
                                  "sites": 1, "n": 500, "sampling_frame": "general population", "value": 0.45}],
                "comparison": "matches", "chosen": {"value": 0.45, "rule": "fixture"},
            },
            "parameter:eff_b": {
                "model_value": 0.30, "model_source": "dossier:E2",
                "observations": [{"source": "Study B", "where": "Table 2", "year": 2025,
                                  "sites": 1, "n": 500, "sampling_frame": "general population", "value": 0.30}],
                "comparison": "matches", "chosen": {"value": 0.30, "rule": "fixture"},
            },
        }

        def _verify_pr20_outputs(run_dir: str, *, allow_unsigned: bool = False) -> tuple[bool, str]:
            gf = CT.gate_findings(run_dir)
            if allow_unsigned:
                gf = [f for f in gf if f.get("kind") != "analysis_contract_unsigned"]
            cal_art = (_y.safe_load(open(os.path.join(run_dir, "analysis", "calibration.yaml"), encoding="utf-8")) or {}).get("data") or {}
            cfit_art = (_y.safe_load(open(os.path.join(run_dir, "analysis", "calibration_fit.yaml"), encoding="utf-8")) or {}).get("data") or {}
            ce_art = (_y.safe_load(open(os.path.join(run_dir, "analysis", "cost_effectiveness.yaml"), encoding="utf-8")) or {}).get("data") or {}
            th = cal_art.get("theta") or {}
            br_hat, ar_hat = float(th.get("base_rate", -1.0)), float(th.get("age_ratio", -1.0))
            cal_ok = (
                abs(br_hat - br_true) < 0.03 and abs(ar_hat - ar_true) < 0.08
                and not (cal_art.get("units_fitted") or [])
                and len(cfit_art.get("by_stream") or {}) == 4
                and int(cfit_art.get("df", 0)) > 0
                and isinstance(cfit_art.get("holdout"), dict)
            )
            hz_ok = "fiscal_3yr" in (ce_art.get("horizons") or {})
            surfs = (((ce_art.get("perspectives") or {}).get("health_system") or {}).get("price_surfaces") or {})
            sf_ok = bool(surfs) and os.path.isfile(os.path.join(run_dir, "analysis", "cea_price_surfaces.csv"))
            tight_a = ((((ce_art.get("budget_envelopes") or {}).get("envelopes") or {}).get("cap_tight") or {}).get("strategies") or {}).get("arm_a") or {}
            be_ok = (
                tight_a.get("scaling_mode") == "mechanistic_brentq"
                and tight_a.get("fits_envelope") is False
                and 0.0 < float(tight_a.get("scale", 0.0)) < 1.0
                and abs(float(tight_a.get("spend", 0.0)) - 120000.0) <= 50.0
            )
            figs_ok = all(os.path.isfile(os.path.join(run_dir, "figures", fn)) for fn in ("price_surface.png", "budget_frontier.png"))
            aud = DELIV.audit_deliverables(run_dir, write=False)
            deliv_ok = aud.get("counts", {}).get("missing") == 0 and aud.get("counts", {}).get("delivered") == 3
            if not (gf == [] and cal_ok and hz_ok and sf_ok and be_ok and figs_ok and deliv_ok):
                return False, (
                    f"gf={[f.get('kind') for f in gf]}, br={br_hat:.4f}, ar={ar_hat:.4f}, "
                    f"streams={sorted((cfit_art.get('by_stream') or {}).keys())}, df={cfit_art.get('df')}, "
                    f"hz_ok={hz_ok}, sf_ok={sf_ok}, tight_a={tight_a}, figs_ok={figs_ok}, aud={aud.get('counts')}"
                )
            return True, f"br={br_hat:.3f}, ar={ar_hat:.3f}, streams=4, df={cfit_art.get('df')}, tight_scale={tight_a.get('scale'):.3f}"

        st = SM.init_run(
            td, spec_pr20["question"], signoff="lead", derived_inputs=False,
            engine_unsandboxed=dev_un, autonomous_closure=True,
        )
        tasks = StubTasks({
            "spec": spec_pr20,
            "evidence": ev_entries,
            "build_engine": lambda _rd, _pk, _eid: eng_files,
            "critics": {},
            "manuscript": "PR 20 canary report.\n",
        })
        logs: list[str] = []
        status = SM.Machine(
            td, tasks, st, backend=AB.backend("toolkit"), log=logs.append, cross_engine_check=False,
        ).run()
        if dev_un:
            end_st = SM.load_state(td)
            hist_edges = {(h.get("from"), h.get("to")) for h in (end_st.history or []) if h.get("from") and h.get("to")}
            req_edges = {
                ("ENGINE_BUILD", "ENGINE_ADMIT"),
                ("ENGINE_ADMIT", "ENGINE_REVIEW"),
                ("ENGINE_REVIEW", "ENGINE_SIGN"),
                ("ENGINE_SIGN", "ANALYZE"),
            }
            if not req_edges.issubset(hist_edges):
                return "fail", f"PR20 BuiltEngine macOS path missed stages: got={sorted(hist_edges)}, status={status!r}, tail={logs[-8:]}"
            # On macOS (no bwrap), verify the full PR 20 analysis + figures + deliverables stack using the same Model in-process
            from toolkit.analysis import run as ARUN
            from toolkit.engines.contract import EngineCard, Outcomes, ParamSpec
            from toolkit.spec import schema as SCH

            class _DirectPR20Engine:
                def describe(self):
                    return EngineCard(
                        name="built:pf_pr20_canary", version="0.1",
                        mechanisms=["age_stratified_hazard_ratio", "mechanistic_uptake_saturation", "exponential_survival"],
                        components={"comp_a": [0, 1], "comp_b": [0, 1]},
                        unit_attributes={"N": "pop", "haz_mult": "baseline hazard multiplier"},
                        outputs={"per_capita": ["cases", "severe_events"], "windows": ["surv_index"], "cost_drivers": ["doses_a", "doses_b"]},
                        age_groups=["g0", "g1"], valid_ranges={"N": [1000.0, 2000000.0], "haz_mult": [0.5, 2.5]},
                    )

                def parameters(self):
                    return [
                        ParamSpec("base_rate", 0.20, "calibrated", units="per_year", lo=0.05, hi=0.35, source="dossier:E0"),
                        ParamSpec("age_ratio", 0.50, "calibrated", units="ratio", lo=0.20, hi=1.00, source="dossier:E0"),
                        ParamSpec("eff_a", 0.45, "fixed", units="share", lo=0.20, hi=0.80, source="dossier:E1"),
                        ParamSpec("eff_b", 0.30, "fixed", units="share", lo=0.10, hi=0.70, source="dossier:E2"),
                        ParamSpec("uptake_a", 1.0, "fixed", units="share", lo=0.0, hi=1.0, source="dossier:E3"),
                        ParamSpec("uptake_b", 1.0, "fixed", units="share", lo=0.0, hi=1.0, source="dossier:E3"),
                    ]

                def run(self, params, unit, package, horizon, seed=1):
                    w0, w1 = getattr(horizon, "window", None) or (horizon.start, horizon.stop)
                    dt = max(float(w1) - float(w0), 1e-6)
                    hm = float(unit.attributes["haz_mult"])
                    br = float(params.get("base_rate", 0.20))
                    ar = float(params.get("age_ratio", 0.50))
                    ea = float(params.get("eff_a", 0.45))
                    eb = float(params.get("eff_b", 0.30))
                    ua = max(0.0, min(1.0, float(params.get("uptake_a", 1.0))))
                    ub = max(0.0, min(1.0, float(params.get("uptake_b", 1.0))))
                    ca = int(package.components.get("comp_a", 0))
                    cb = int(package.components.get("comp_b", 0))
                    red = max(0.05, (1.0 - (ea * ua if ca else 0.0)) * (1.0 - (eb * ub if cb else 0.0)))
                    h0 = br * hm * red
                    h1 = br * ar * hm * red
                    c0 = 1.0 - math.exp(-h0 * dt)
                    c1 = 1.0 - math.exp(-h1 * dt)
                    surv0 = math.exp(-h0 * dt)
                    return Outcomes(
                        per_capita={"cases": {"g0": c0, "g1": c1}, "severe_events": {"g0": 0.20 * c0, "g1": 0.05 * c1}},
                        windows={"w0": {"surv_index": surv0}},
                        cost_drivers={"doses_a": float(ca) * ua * dt, "doses_b": float(cb) * ub * dt},
                        meta={"age_shares": {"g0": 0.4, "g1": 0.6}},
                    )

            with tempfile.TemporaryDirectory() as td_loc:
                for fn in ("units.csv", "train_targets.csv", "holdout_targets.csv", "deliverables.yaml"):
                    SIO.write_nofollow(td_loc, fn, SIO.read_nofollow(td, fn)[0], atomic=True)
                sp_loc = dict(spec_pr20)
                sp_loc["engine"] = {"ref": "toolkit.engines.contract:ToyEngine"}
                sp_loc.pop("evidence", None)
                SIO.write_nofollow(td_loc, "decision_spec.yaml", _y.safe_dump(sp_loc, sort_keys=False).encode("utf-8"), atomic=True)
                orig_load = SCH.load_engine
                SCH.load_engine = lambda _e, **_kw: _DirectPR20Engine()
                try:
                    ARUN.run(td_loc, unsigned=True, log=lambda *_: None)
                    ok_v, msg_v = _verify_pr20_outputs(td_loc, allow_unsigned=True)
                finally:
                    SCH.load_engine = orig_load
                if not ok_v:
                    return "fail", f"PR20 macOS split verification failed: {msg_v}"
            return "pass", f"PR20 canary (dev macOS split: BuiltEngine->ENGINE_SIGN + in-process multi-stream/horizon/2D-surface/brentq-uptake: {msg_v})"

        if status not in ("completed", "completed_scope_declared"):
            end_st = SM.load_state(td)
            return "fail", f"PR20 Linux canary did not complete: status={status!r}, stage={end_st.stage!r}, tail={logs[-8:]}"
        ok_v, msg_v = _verify_pr20_outputs(td)
        if not ok_v:
            return "fail", f"PR20 Linux canary outputs failed: {msg_v}"
        exp_res = EB.export_run(td, verify=True)
        if not (exp_res.get("verified") or {}).get("ok"):
            return "fail", f"PR20 export_bundle --verify failed: {exp_res.get('verified')}"
    return "pass", f"PR20 full-stack BuiltEngine(bwrap) canary ({msg_v}, export_bundle verified, 0 findings)"


def check_matrix() -> list[CheckResult]:
    return [
        _run_check("matrix:spec_validate_mcp", "matrix", _case_spec_validate_mcp),
        _run_check("matrix:deliverable_allocation_e2e", "matrix", _case_deliverable_allocation_e2e),
        _run_check("matrix:deliverable_cea_standalone_e2e", "matrix", _case_deliverable_cea_standalone_e2e),
        _run_check("matrix:deliverable_estimates_steps", "matrix", _case_deliverable_estimates_steps),
        _run_check("matrix:built_engine_presign_coverage", "matrix", _case_built_engine_presign_coverage),
        _run_check("matrix:built_engine_a8_retry_and_departure", "matrix", _case_built_engine_a8_retry_and_departure),
        _run_check("matrix:built_engine_a6_edges", "matrix", _case_built_engine_a6_edges),
        _run_check("matrix:acquire_views_evidence_and_derivation", "matrix", _case_acquire_views_evidence_and_derivation),
        _run_check("matrix:presign_spec_review", "matrix", _case_presign_spec_review),
        _run_check("matrix:calibration_holdout_e2e", "matrix", _case_calibration_holdout_e2e),
        _run_check("matrix:post_analyze_auto_amend_e2e", "matrix", _case_post_analyze_auto_amend_e2e),
        _run_check("matrix:ratchet_commit_on_success", "matrix", _case_ratchet_commit_on_success),
        _run_check("matrix:ratchet_multi_round_carryover", "matrix", _case_ratchet_multi_round_carryover),
        _run_check("matrix:fast_verify_mcp_loop", "matrix", _case_fast_verify_mcp_loop),
        _run_check("matrix:parallel_research_threads", "matrix", _case_parallel_research_threads),
        _run_check("matrix:owner_gate_steer_lifecycle", "matrix", _case_owner_gate_steer_lifecycle),
        _run_check("matrix:full_stack_built_cea_departure_canary", "matrix", _case_full_stack_built_cea_departure_canary),
        _run_check("matrix:joint_cal_multihorizon_budget_cea_canary", "matrix", _case_joint_cal_multihorizon_budget_cea_canary),
    ]


def run_preflight(*, env: bool = True, matrix: bool = True, require_sandbox: bool = False) -> dict:
    t0 = time.monotonic()
    results: list[CheckResult] = []
    if env:
        results.extend(check_environment(require_sandbox=require_sandbox))
    if matrix:
        results.extend(check_matrix())
    n_fail = sum(1 for r in results if r.status == "fail")
    n_warn = sum(1 for r in results if r.status == "warn")
    return {
        "ok": n_fail == 0,
        "elapsed_s": round(time.monotonic() - t0, 2),
        "counts": {"pass": len(results) - n_fail - n_warn, "warn": n_warn, "fail": n_fail, "total": len(results)},
        "results": [asdict(r) for r in results],
    }


def _self_test() -> int:
    fails: list[str] = []

    def ok(cond: bool, msg: str) -> None:
        print(("PASS " if cond else "FAIL ") + msg)
        if not cond:
            fails.append(msg)

    # PF1: require_sandbox=True fails closed when sandbox_kind returns None; False warns
    st_req, _ = _check_sandbox(lambda: None, "probe", require_sandbox=True)
    st_opt, _ = _check_sandbox(lambda: None, "probe", require_sandbox=False)
    st_ok, _ = _check_sandbox(lambda: "bwrap", "probe", require_sandbox=True)
    ok(st_req == "fail" and st_opt == "warn" and st_ok == "pass",
       f"PF1 sandbox probe fails closed under --require-sandbox and passes with bwrap ({st_req}, {st_opt}, {st_ok})")

    # PF2: full preflight passes cleanly in this environment (requiring sandbox when MA_REQUIRE_SANDBOX=1)
    rep = run_preflight(env=True, matrix=True, require_sandbox=os.environ.get("MA_REQUIRE_SANDBOX") == "1")
    for r in rep["results"]:
        ok(r["status"] != "fail", f"PF2 {r['name']} [{r['status']}, {r['elapsed_s']}s]: {r['detail']}")
    ok(rep["ok"] and rep["counts"]["total"] == 23,
       f"PF3 full preflight report ok={rep['ok']} counts={rep['counts']} ({rep['elapsed_s']}s)")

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
    ap.add_argument("--env-only", action="store_true", help="run only Layer 1 environment/sandbox/allowlist checks")
    ap.add_argument("--matrix-only", action="store_true", help="run only Layer 2 $0 combinatorial StubTasks matrix")
    ap.add_argument("--require-sandbox", action="store_true", help="fail closed if bwrap sandbox is unavailable")
    ap.add_argument("--json", action="store_true", help="emit JSON report on stdout")
    a = ap.parse_args(argv)
    if a.env_only and a.matrix_only:
        ap.error("--env-only and --matrix-only are mutually exclusive")
    rep = run_preflight(env=not a.matrix_only, matrix=not a.env_only, require_sandbox=a.require_sandbox)
    if a.json:
        print(json.dumps(rep, indent=2))
    else:
        for r in rep["results"]:
            tag = {"pass": "PASS", "warn": "WARN", "fail": "FAIL"}[r["status"]]
            print(f"{tag:4s}  {r['name']:44s} ({r['elapsed_s']:4.2f}s)  {r['detail']}")
        c = rep["counts"]
        print(f"\npreflight: {c['pass']} pass, {c['warn']} warn, {c['fail']} fail ({rep['elapsed_s']:.2f}s)")
    return 0 if rep["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
