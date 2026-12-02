#!/usr/bin/env python3
"""Benchmark coverage: which package components each engine benchmark speaks to (owner decisions 2026-11-12/13).

    python3 toolkit/engines/benchmark_coverage.py --self-test

An engine is not eligible for a spec when a benchmark covering a component value the spec uses is not `in_band`
in the engine's verified benchmark record, or when a used component has no covering benchmark, unless the
signed spec declares a departure for it (`engine_departures`; signed by the owner, or provisionally by the lead).
The check runs at the engine choice, when the spec is signed and when the analysis validates the spec (`assess`,
`spec_problems`).

Each engine with a benchmark pack keeps `benchmark_coverage.yaml` beside its module (yaml: it does not change the
engine's code fingerprint):

    engine: <card name>                         # must equal the engine assessed
    absent_values: {<component>: [<value meaning "not delivered">]}
    benchmarks:                                 # exactly the pack's benchmark ids
      <id>: {covers: {<component>: [<values>]}, estimand: <ESTIMANDS>, versus: {<component>: <value>},
             match: any | all, effect_parameters: [<engine parameter>], cost_drivers: [<engine cost driver>]}
      <id>: {covers: {}, covers_none_because: <text>}
    components_without_benchmark: {<component>: {reason: <text>, effect_parameters: [...]}}   # these block
    effects_from_spec: {<component> | "*": <reason>}    # the spec supplies the effect: listed, not gating

Rules. Only `in_band` passes: `out_of_band` contradicts the trial; `not_assessable` gives no evidence;
`band_mis_based` says the band cannot be met at the pack's prices. Both roles gate: a held-out benchmark is
validation (its result stands, no parameter is tuned toward it) and a fit target out of band means the fit
failed. `match: all` applies only when some package the spec allows holds every covered component. A
`cost_per_outcome` benchmark gates a component only when the spec charges it through an engine cost output
(a per_outcome cost item whose `analysis.cost_outputs` driver is in the benchmark's `cost_drivers`); otherwise it is
reported. The record is the engine's verified record for the configuration in use (benchmark.verified_results);
the card's copied rows are never read. An engine with a pack and no coverage file is refused; only the exact
self-test toys are exempt.

A departure: {engine, benchmark | component, reason, decision_test}. It counts when the spec is signed by the owner
(the sign-off record's signed_by), or, as `provisional_lead` (owner default D2, 2026-11-20), by the lead of a
`--signoff lead` run: results.md lists those as provisional, the lead's, not reviewed by the owner. Either way it
counts only when its decision test varies the related effect: a
parameter_value test on one of the entry's effect_parameters, or an interaction_rescale test naming a spec
component that delivers the covered engine component. Nothing here names a disease.
"""
from __future__ import annotations

import hashlib
import itertools
import os
import sys

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

FILE = "benchmark_coverage.yaml"
ESTIMANDS = ("effect_vs_none", "effect_vs_component", "durability", "interaction", "cost_per_outcome")
ROLE_MEANING = {"held_out": "held-out validation; the result stands, no parameter is tuned toward it",
                "fit": "a fit target the fitted engine misses (the fit failed)",
                "unknown": "role not recorded"}
DEPARTURE_FIELDS = ("engine", "benchmark", "component", "reason", "decision_test", "range_fraction")
OVERRIDES: dict = {}          # self-tests only: engine ref -> coverage file
# The signature states under which a departure counts: the owner's, the owner's about to sign, a lead's (D2)
COUNTING = ("signed", "proposed", "provisional_lead")


def canonical(ref: str) -> tuple[str, str]:
    """(module:Class where the class is defined, its directory): an alias import resolves to the same class, so it
    reads the same coverage file and pack (#215 review round 3)."""
    import inspect
    from toolkit.spec import schema
    cls = schema.engine_class(ref)
    return f"{cls.__module__}:{cls.__name__}", os.path.dirname(os.path.abspath(inspect.getfile(cls)))


def path_for(ref: str) -> str:
    """The coverage file beside the module that defines the engine class (OVERRIDES: self-tests)."""
    if ref in OVERRIDES:
        return OVERRIDES[ref]
    from toolkit.spec import schema
    try:
        c, d = canonical(ref)
    except schema.UnregisteredEngine:     # never the coverage or pack of the module's registered engine (#367)
        return os.path.join(ROOT, "unregistered-engine", FILE)
    except Exception:  # noqa: BLE001 -- a reference that does not resolve: its own path (then no file: refused)
        return os.path.join(ROOT, *str(ref).split(":", 1)[0].split(".")[:-1], FILE)
    return OVERRIDES.get(c) or os.path.join(d, FILE)


def load(path: str) -> tuple[dict | None, list[str]]:
    """(coverage, problems); (None, []) when the file does not exist."""
    if not os.path.exists(path):
        return None, []
    try:
        doc = yaml.safe_load(open(path)) or {}
    except (OSError, yaml.YAMLError) as e:
        return {}, [f"{FILE} unreadable: {e}"]
    return doc, problems(doc)


def _txt(x) -> bool:
    return isinstance(x, str) and bool(x.strip())


def problems(doc) -> list[str]:
    """Shape problems of a coverage document (fail closed: any problem makes the engine ineligible)."""
    if not isinstance(doc, dict) or not _txt(doc.get("engine")) or not isinstance(doc.get("benchmarks"), dict):
        return [f"{FILE}: needs engine (the card name) and a benchmarks mapping"]
    bad = []
    for k in ("absent_values", "components_without_benchmark", "effects_from_spec"):
        if not isinstance(doc.get(k, {}), dict):
            bad.append(f"{FILE}: {k} must be a mapping")
    for c, e in (doc.get("components_without_benchmark") or {}).items():
        if not (isinstance(e, dict) and _txt(e.get("reason"))):
            bad.append(f"{FILE}: components_without_benchmark.{c} needs a reason")
    bad += [f"{FILE}: effects_from_spec.{c} needs a reason" for c, w in (doc.get("effects_from_spec") or {}).items()
            if not _txt(w)]
    for i, e in doc["benchmarks"].items():
        cov = e.get("covers") if isinstance(e, dict) else None
        if not isinstance(cov, dict) or not all(isinstance(v, list) and v for v in cov.values()):
            bad.append(f"{FILE}: {i}: covers must map components to non-empty value lists")
        elif not cov and not _txt(e.get("covers_none_because")):
            bad.append(f"{FILE}: {i}: a benchmark that covers no component says why (covers_none_because)")
        elif cov and e.get("estimand") not in ESTIMANDS:
            bad.append(f"{FILE}: {i}: estimand {e.get('estimand')!r} not in {ESTIMANDS}")
        elif cov and e.get("estimand") == "effect_vs_component" and not isinstance(e.get("versus"), dict):
            bad.append(f"{FILE}: {i}: an effect against another component names it (versus)")
        elif cov and e.get("estimand") == "cost_per_outcome" and not e.get("cost_drivers"):
            bad.append(f"{FILE}: {i}: a cost-per-outcome benchmark names the engine cost drivers it prices")
        elif e.get("match", "any") not in ("any", "all"):
            bad.append(f"{FILE}: {i}: match must be any or all")
    return bad


# ------------------------------------------------------------------ what the spec uses
def _packages(raw: dict) -> list:
    """The packages the spec allows: the effective set (schema.Spec.packages(), after envelope pruning) when the
    caller gives it (raw["_packages"]), else explicit or generated with at most one component per group."""
    if raw.get("_packages") is not None:
        return [set(p) for p in raw["_packages"]]
    from toolkit.alloc import costs
    o = raw.get("options") or {}
    comps = o.get("components") or {s: {} for s in (o.get("engine_map") or {})}
    return [set(p) for p in costs.packages(dict(o, components=comps,
                                                packages=o.get("packages") or {"generate": True})).values()]


def _smap(raw: dict, absent: dict) -> dict:
    """spec component -> {(engine component, value)} it delivers (absent values dropped), for the spec components
    some allowed package holds (review round 2: a component in no package is never delivered)."""
    em = (raw.get("options") or {}).get("engine_map") or {}
    inpk = set().union(*_packages(raw)) if em else set()
    return {s: {(c, v) for c, v in (m or {}).items() if v not in (absent.get(c) or [])}
            for s, m in em.items() if s in inpk}


def _drivers(raw: dict) -> set:
    """Engine cost drivers the spec charges anywhere (per_outcome cost items through analysis.cost_outputs, whichever
    component owns the item: review round 2)."""
    outs = (raw.get("analysis") or {}).get("cost_outputs") or {}
    return {(outs.get(it.get("outcome")) or {}).get("cost_driver")
            for it in (raw.get("options") or {}).get("cost_items") or []
            if isinstance(it, dict) and it.get("basis") == "per_outcome"} - {None}


def _hits(entry: dict, smap: dict, raw: dict) -> list:
    """(spec component, engine component, value) the entry applies to; [] when it does not apply."""
    cov = entry.get("covers") or {}
    hits = [(s, c, v) for s, pairs in smap.items() for c, v in pairs if v in (cov.get(c) or [])]
    if entry.get("match") == "all" and hits:
        need = set(cov)
        ok = any(need <= {c for s, c, _v in hits if s in pk} for pk in _packages(raw))
        return hits if ok else []
    return hits


def _vt(v) -> tuple:
    try:
        return tuple(int(x) for x in str(v).split("."))
    except ValueError:
        return (0,)


def effect_parameters(entry: dict, version: str) -> list:
    """The entry's effect parameters for an engine version: a name, or {name, from_version} (a parameter added in a
    later engine version counts only from it)."""
    out = []
    for p in (entry or {}).get("effect_parameters") or []:
        if isinstance(p, dict):
            if _vt(version) >= _vt(p.get("from_version", "0")):
                out.append(p.get("name"))
        else:
            out.append(p)
    return out


def _param_problems(cov: dict, version: str, names: set) -> list:
    ents = list(cov["benchmarks"].items()) + list((cov.get("components_without_benchmark") or {}).items())
    return [f"{FILE}: {k}: effect parameter {p!r} is not a parameter of engine version {version}"
            for k, e in ents for p in effect_parameters(e, version) if p not in names]


# ------------------------------------------------------------------ departures
def departure_problems(raw: dict) -> list[str]:
    """Shape of the spec's `engine_departures` (each names an existing decision test)."""
    deps = raw.get("engine_departures")
    if deps is None:
        return []
    if not isinstance(deps, list):
        return ["engine_departures must be a list"]
    tests = {str(t.get("id")) for t in ((raw.get("analysis") or {}).get("decision_tests") or []) if isinstance(t, dict)}
    bad, seen = [], set()
    for j, d in enumerate(deps):
        if not isinstance(d, dict):
            bad.append(f"engine_departures[{j}] must be a mapping")
            continue
        bad += [f"engine_departures[{j}]: unknown field {k}" for k in d if k not in DEPARTURE_FIELDS]
        bad += [f"engine_departures[{j}]: {k} must be a non-empty text" for k in ("engine", "reason")
                if not _txt(d.get(k))]
        if _txt(d.get("benchmark")) == _txt(d.get("component")):
            bad.append(f"engine_departures[{j}]: name a benchmark or a component (exactly one)")
        if str(d.get("decision_test")) not in tests:
            bad.append(f"engine_departures[{j}]: decision_test {d.get('decision_test')!r} must be an "
                       "analysis.decision_tests id (a departure names the decision test that varies the effect)")
        rf = d.get("range_fraction")
        if rf is not None and not (isinstance(rf, (int, float)) and 0 < rf <= 1):
            bad.append(f"engine_departures[{j}]: range_fraction must be a number in (0, 1]")
        key = (d.get("engine"), d.get("benchmark") or d.get("component"))
        if key in seen:
            bad.append(f"engine_departures[{j}]: a second departure for {key[1]} of {key[0]}")
        seen.add(key)
    return bad


def signature(run_dir: str | None, by: str | None = None) -> str:
    """"signed" when the run's spec is signed by the owner and unchanged, "provisional_lead" when it is signed by the
    lead and unchanged in a `--signoff lead` run (D2: an unattended run; its departures count as provisional),
    "proposed" when it has no sign-off yet (or `by` is the owner about to sign; "provisional_lead" for the lead about
    to sign), else "unsigned" (another signer, a lead's record in a run that is not a lead run, or a spec changed
    since)."""
    if by is not None:          # Codex r2 of #313: the lead about to sign counts only in a lead run
        return "proposed" if by == "owner" else \
            "provisional_lead" if by == "lead" and run_dir and lead_run(run_dir) else "unsigned"
    if not run_dir:
        return "unsigned"
    from toolkit.spec import signoff
    rec = signoff._spec_record(run_dir)
    if rec is None:
        return "proposed"
    try:
        sha = hashlib.sha256(open(os.path.join(run_dir, signoff.SPEC), "rb").read()).hexdigest()
    except OSError:
        return "unsigned"
    if (rec.get("sha256") or {}).get(signoff.SPEC) != sha:
        return "unsigned"
    if rec.get("signed_by") == "owner":
        return "signed"
    return "provisional_lead" if rec.get("signed_by") == "lead" and lead_run(run_dir) else "unsigned"


def lead_run(run_dir: str) -> bool:
    """Is this a `--signoff lead` run (the harness's run_state.json says so)? Codex r1 of #313 (P1): a lead's record in
    an owner run (written outside the run's own SIGN, which waits for the owner there) never credits a departure. An
    unreadable or missing state is not a lead run (fail closed)."""
    import json
    try:
        with open(os.path.join(run_dir, "run_state.json"), encoding="utf-8") as f:
            st = json.load(f)
    except (OSError, ValueError):
        return False
    return isinstance(st, dict) and st.get("signoff") == "lead"


# ------------------------------------------------------------------ the check
def gate(cov, cov_problems, engine_name, raw, record, departures, departures_status, pack=None,
         has_benchmarks: bool = False, runs=None, version: str = "0", param_names=None, trained=None,
         policy: str = "registered") -> dict:
    """Benchmark precondition for one engine. `record()` returns (rows, problem) for the configuration in use;
    `pack` is the pack the coverage file was written for; `runs(test_id, effect, rows)` -> (ok, why) says whether a
    departure's decision test runs and changes the effect (toolkit/spec/preconditions.decision_test_runs).
    `trained` {id: declaration digest}: the benchmarks a declared net-effect posterior's fit trains on
    (posterior_trained); one whose record row is bound to that same declaration (band_sha256) takes its status from the
    fit's verified chosen point, every other one from the record. `policy="built"` (docs/design/agent-built-engines.md
    §4.2, BE15): refuses `effects_from_spec`, disables the trained-posterior exemption, and accepts only `in_band`
    unless a valid signed departure covers the failing or uncovered component. Returns {why_not, departures, blocking,
    reported, uncovered, record, status_source {benchmark: posterior_chosen_point | results.yaml}}."""
    if policy not in ("registered", "built"):
        raise ValueError(f"unknown benchmark_coverage policy {policy!r} (expected 'registered' or 'built')")
    out = {"why_not": [], "departures": [], "blocking": [], "reported": [], "uncovered": {}, "record": None,
           "card_rows_disagree": [], "status_source": {}}
    trained = {} if policy == "built" else dict(trained or {})
    if cov is None:
        if pack is not None or has_benchmarks:
            out["why_not"].append(f"the engine has a benchmark pack but no {FILE} saying which components it covers")
        return out
    if cov_problems:
        out["why_not"] += cov_problems
        return out
    if cov["engine"] != engine_name:
        out["why_not"].append(f"{FILE} is for engine {cov['engine']!r}, not {engine_name!r}")
        return out
    entries = cov["benchmarks"]
    decl = {b.get("id"): b for b in (pack or {}).get("benchmarks") or [] if isinstance(b, dict)}
    if pack is not None and sorted(map(str, decl)) != sorted(map(str, entries)):
        out["why_not"].append(f"{FILE} does not map exactly the pack's benchmarks (missing "
                              f"{sorted(set(decl) - set(entries))}, extra {sorted(set(entries) - set(decl))})")
        return out
    if param_names is not None:
        pp = _param_problems(cov, version, set(param_names))
        if pp:
            out["why_not"] += pp
            return out
    smap = _smap(raw, cov.get("absent_values") or {})
    used = {(c, v) for pairs in smap.values() for c, v in pairs}
    deps = {(d.get("benchmark") or d.get("component")): d for d in departures or []
            if isinstance(d, dict) and d.get("engine") == engine_name}
    pending = []          # (key, why_not text, effect parameters, spec components, failing record)
    covered = {(c, v) for e in entries.values() for c, vals in (e.get("covers") or {}).items() for v in vals}
    nob = cov.get("components_without_benchmark") or {}
    efs = cov.get("effects_from_spec") or {}
    if policy == "built" and efs:
        out["why_not"].append(f"built coverage policy refuses effects_from_spec ({sorted(efs)})")
        efs = {}
    for c in sorted({c for c, v in used - covered}):
        if c in efs or "*" in efs:
            out["uncovered"][c] = efs.get(c, efs.get("*"))
            continue
        e = nob.get(c)
        kind = (f"component {c}: no benchmark covers its effect ({e['reason']})" if e else
                f"component {c}: {FILE} names no benchmark for it")
        pending.append((c, kind + "; the engine is not eligible for it without an owner-signed departure naming a "
                        "decision test on its effect", effect_parameters(e, version),
                        {s for s, pairs in smap.items() if any(cc == c for cc, _ in pairs)},
                        {"benchmark_status": "no benchmark", "role": "none", "components": [c]}, {}))
    drivers = _drivers(raw)
    relevant = {}
    for i, e in entries.items():
        h = _hits(e, smap, raw)
        if not h:
            continue
        if e.get("estimand") == "cost_per_outcome" and not drivers & set(e.get("cost_drivers")):
            out["reported"].append({"id": i, "why": "the spec prices the component itself, not through this "
                                                     "engine cost output"})
            continue
        relevant[i] = h
    rows = None
    if relevant or out["reported"] or pending:
        rows, why = record()
        out["record"] = why or "verified"
        if why and (relevant or out["reported"]):
            out["why_not"].append(f"benchmark record refused ({why}): the benchmarks covering "
                                  f"{', '.join(sorted(relevant) or [r['id'] for r in out['reported']])} cannot be "
                                  "read for this engine configuration")
            return out
        rows = None if why else rows
    if rows is not None:
        ids = [r.get("id") for r in rows]
        bad = []
        if len(ids) != len(set(ids)):
            bad.append(f"the benchmark record lists an id twice ({sorted({i for i in ids if ids.count(i) > 1})})")
        elif set(ids) != set(entries):
            bad.append(f"the benchmark record's ids differ from {FILE} (record only "
                       f"{sorted(set(ids) - set(entries))}, coverage only {sorted(set(entries) - set(ids))})")
        elif pack is not None:          # review round 2: bind the coverage to the declarations actually verified
            from toolkit.engines.benchmark_sources import band_digest
            off = sorted(r["id"] for r in rows if r.get("band_sha256") != band_digest(decl[r["id"]], pack))
            if off:
                bad.append(f"the benchmark record scored {off} against another declaration than the pack {FILE} "
                           "was written for (same id, different band, arms or setting)")
        if bad:                         # fail closed; the uncovered components below are still named
            out["why_not"] += bad
            rows, relevant = None, {}
    if rows is not None:
        byid = {r["id"]: r for r in rows}
        for rp in out["reported"]:
            rp.update(status=byid[rp["id"]].get("status"), role=byid[rp["id"]].get("role", "unknown"))
        for rp in out["reported"]:
            out["status_source"][rp["id"]] = "results.yaml"
        for i, hits in sorted(relevant.items()):
            r = byid[i]
            st, role = r.get("status", "missing"), r.get("role", "unknown")
            # owner, 19 Nov: a fit target of the declared posterior is in band at the chosen point the run uses
            # (load_posterior's finalize replay); the record's card-default row does not gate it
            fitted_here = i in trained and r.get("band_sha256") == trained[i]      # the same declaration (Codex r1)
            out["status_source"][i] = "posterior_chosen_point" if fitted_here else "results.yaml"
            if st == "in_band" or fitted_here:
                continue
            comps = sorted({f"{c}={v}" for _s, c, v in hits})
            pending.append((i, f"benchmark {i} ({r.get('metric', '')}; role {role}: "
                               f"{ROLE_MEANING.get(role, ROLE_MEANING['unknown'])}) covers {', '.join(comps)} and is "
                               f"{st} (computed {r.get('computed')}, band {r.get('band')}): the engine is not eligible "
                               f"for it without an owner-signed engine_departures entry naming benchmark: {i}",
                            effect_parameters(entries[i], version), {s for s, _c, _v in hits},
                            {"benchmark_status": st, "role": role, "components": comps},
                            {"benchmark": i, "estimand": entries[i].get("estimand"), "rescaled": entries[i].get("rescaled"),
                             "maps": {s_: {c_ for c_, _v in prs} for s_, prs in smap.items()},
                             "pair": {c: {s for s, cc, _v in hits if cc == c} for c in (entries[i].get("covers") or {})}}))
    counts = departures_status in COUNTING
    comp_deps = {d.get("component") for d in departures or []
                 if isinstance(d, dict) and d.get("engine") == engine_name and d.get("component")}
    for key, kind, params, comps, failing, ctx in pending:
        d = deps.get(key)
        if d is not None and counts:
            ok, why = (runs or (lambda *a: (False, "no decision-test check available")))(
                d.get("decision_test"), dict(ctx, parameters=params, components=comps,
                                             range_fraction=d.get("range_fraction")), rows)
            if ok:
                out["departures"].append(dict(d, status=departures_status, **failing))
                continue
            kind += f"; its departure does not count: decision test {d.get('decision_test')!r} {why}"
        elif d is not None:
            kind += "; its departure does not count: the spec is not signed by the owner or the lead (or changed since)"
        elif failing["role"] != "none":
            covered_comps = sorted(set((entries.get(key) or {}).get("covers") or {}) & comp_deps)
            if covered_comps:
                kind += (f"; note: component departure(s) {covered_comps} only cover uncovered components, "
                         f"not out-of-band benchmark {key!r} (declare benchmark: {key!r})")
        out["why_not"].append(kind)
        if failing["role"] != "none":
            out["blocking"].append({"id": key, "role": failing["role"], "status": failing["benchmark_status"]})
    return out


def _pack(ref: str, engine_obj=None) -> dict | None:
    """The benchmark pack the coverage file was written for: verified bench/pack.yaml when defined
    (BuiltEngine), else `engine_obj.pack_path`, else beside the coverage file."""
    if engine_obj is not None and callable(getattr(engine_obj, "read_verified_bench", None)):
        try:
            return yaml.safe_load(engine_obj.read_verified_bench("bench/pack.yaml").decode("utf-8")) or {}
        except (ValueError, UnicodeDecodeError, yaml.YAMLError):
            return None
    p = getattr(engine_obj, "pack_path", None) if engine_obj is not None else None
    p = p or os.path.join(os.path.dirname(path_for(ref)), "benchmarks", "pack.yaml")
    return (yaml.safe_load(open(p)) or {}) if os.path.exists(p) else None


def assess(ref: str, config: dict, raw: dict, departures_status: str, engine_name: str | None = None,
           card_benchmarks=None, base: str | None = None, policy: str | None = None) -> dict:
    """The check for one engine reference and configuration (the one the run uses)."""
    from toolkit.engines import benchmark_sources as BS
    from toolkit.engines.built import BUILT_ADAPTER_REF
    eff_policy = policy if policy is not None else ("built" if ref == BUILT_ADAPTER_REF else "registered")
    try:
        cref = canonical(ref)[0]
    except Exception:  # noqa: BLE001
        cref = ref
    cov, probs = load(path_for(ref))
    trained, why = posterior_trained(raw, ref, config, base)       # before the toy exemption (Codex r1)
    if why:
        return {"why_not": [why], "departures": [], "blocking": [], "reported": [], "uncovered": {}, "record": None,
                "card_rows_disagree": [], "status_source": {}}
    if cov is None and cref in BS.TOY_ENGINE_REFS and cref not in OVERRIDES and ref not in OVERRIDES:
        return {"why_not": [], "departures": [], "blocking": [], "reported": [], "uncovered": {}, "record": "toy",
                "card_rows_disagree": []}
    cache = {}

    def engine():
        if "e" not in cache:
            from toolkit.spec import schema
            from toolkit.engines.built import BUILT_ADAPTER_REF
            if ref == BUILT_ADAPTER_REF:
                cache["e"] = schema.load_engine({"ref": ref, "config": config or {}}, allow_built=True, run_dir=base)
            else:
                cache["e"] = schema.engine_class(ref)(**(config or {}))
        return cache["e"]

    def record():
        if "r" not in cache:
            try:
                from toolkit.engines import benchmark as B
                doc, why = B.verified_results(engine())
                cache["r"] = (doc["benchmarks"], None) if not why else ([], why)
            except Exception as e:  # noqa: BLE001 -- fail closed
                cache["r"] = ([], f"{type(e).__name__}: {e}")
        return cache["r"]
    try:
        card = engine().describe()
        name, version = engine_name or card.name, card.version
        pnames = [p.name for p in engine().parameters()]
    except Exception as e:  # noqa: BLE001
        return {"why_not": [f"the engine cannot describe itself: {type(e).__name__}: {e}"], "departures": [],
                "blocking": [], "reported": [], "uncovered": {}, "record": None, "card_rows_disagree": []}

    def runs(test_id, effect, rows):
        from toolkit.spec import preconditions as PC, schema
        sp = schema.Spec({k: v for k, v in raw.items() if k != "_packages"} | {"engine": {"ref": ref, "config":
                                                                                         config or {}}},
                         base or os.getcwd())
        sp.engine_pending = False
        sp._engine = engine()
        sp._engine_ref = None
        return PC.decision_test_runs(sp, test_id, dict(effect, rows=rows))
    rp = getattr(engine(), "results_path", None)        # the engine's effective results file, its default included
    try:          # the effective packages the run will allocate over (after envelope pruning)
        from toolkit.spec import schema
        if "packages" not in (raw.get("options") or {}):
            raise KeyError("no packages declared")      # a bare filter spec: every combination (_packages)
        raw = dict(raw, _packages=list(schema.Spec(dict(raw, engine={"ref": ref, "config": config or {}}),
                                                   base or os.getcwd()).packages().values()))
    except Exception:  # noqa: BLE001 -- a spec without the sections pruning needs: the declared packages
        pass
    eng_cov_path = getattr(engine(), "coverage_path", None)
    if callable(getattr(engine(), "read_verified_bench", None)) and cov is None:
        try:
            cov = yaml.safe_load(engine().read_verified_bench("bench/benchmark_coverage.yaml").decode("utf-8")) or {}
            probs = problems(cov)
        except (ValueError, UnicodeDecodeError, yaml.YAMLError) as e:
            cov, probs = {}, [f"{FILE} failed signature verification: {e}"]
    elif eng_cov_path and cov is None:
        cov, probs = load(eng_cov_path)
    out = gate(cov, probs, name, raw, record, list(raw.get("engine_departures") or []), departures_status,
               _pack(ref, engine()), has_benchmarks=bool(rp and os.path.exists(str(rp))), runs=runs, version=version,
               param_names=pnames, trained=trained, policy=eff_policy)
    if card_benchmarks and out["record"] == "verified":
        rows = {r.get("id"): r for r in record()[0]}
        out["card_rows_disagree"] = sorted(str(c.get("id")) for c in card_benchmarks if isinstance(c, dict)
                                           and c.get("id") in rows and (c.get("status"), c.get("computed")) !=
                                           (rows[c["id"]].get("status"), rows[c["id"]].get("computed")))
    return out


def posterior_trained(raw: dict, ref: str, config: dict | None, base: str | None, engine=None) -> tuple:
    """({benchmark id: declaration digest}, None): the benchmarks a declared uncertainty.net_effect_posterior's fit
    trains on and the loader verified the chosen point in band on (its `trained`); (None, None) without the field;
    (None, why) when the declared posterior does not load (fail closed)."""
    u = raw.get("uncertainty") if isinstance(raw, dict) else None
    if not isinstance(u, dict) or "net_effect_posterior" not in u:      # malformed: schema validation says so
        return None, None
    try:
        from toolkit.engines import hooks as _hooks
        from toolkit.spec import schema
        sp = schema.Spec({k: v for k, v in raw.items() if k != "_packages"} | {"engine": {"ref": ref, "config":
                                                                                         config or {}}},
                         base or os.getcwd())
        ne = _hooks.external_posterior_sample(sp, engine if engine is not None else sp.engine())
        if not isinstance(ne.get("trained"), dict):
            raise ValueError("the loaded posterior does not say which benchmarks its fit trains on")
        return dict(ne["trained"]), None
    except Exception as e:  # noqa: BLE001 -- fail closed
        return None, f"uncertainty.net_effect_posterior does not load ({type(e).__name__}: {e}): benchmark " \
                     "eligibility cannot take the fit's chosen point"


def departure_targets(raw: dict, ref: str, base: str | None = None, *, engine=None) -> dict:
    """{departure key: {components, benchmark, estimand, pair}}: the spec components each departure's effect lives in
    (a benchmark's covered pairs, or the engine component no benchmark covers), over the effective packages. Read by
    the run's check of what each departure's test did (decision_tests.check_departures)."""
    if engine is not None and callable(getattr(engine, "read_verified_bench", None)):
        try:
            cov = yaml.safe_load(engine.read_verified_bench("bench/benchmark_coverage.yaml").decode("utf-8")) or {}
        except (ValueError, UnicodeDecodeError, yaml.YAMLError):
            cov = None
    elif engine is not None and getattr(engine, "coverage_path", None):
        cov, _p = load(engine.coverage_path)
    else:
        cov, _p = load(path_for(ref))
    if not cov:
        return {}
    try:
        from toolkit.spec import schema
        raw = dict(raw, _packages=list(schema.Spec(raw, base or os.getcwd()).packages().values()))
    except Exception:  # noqa: BLE001
        pass
    smap = _smap(raw, cov.get("absent_values") or {})
    out = {}
    for i, e in (cov.get("benchmarks") or {}).items():
        h = _hits(e, smap, raw)
        out[i] = {"components": {s for s, _c, _v in h}, "benchmark": i, "estimand": e.get("estimand"),
                  "rescaled": e.get("rescaled"),
                  "pair": {c: {s for s, cc, _v in h if cc == c} for c in (e.get("covers") or {})}}
    for s_, pairs in smap.items():
        for c, _v in pairs:
            out.setdefault(c, {"components": set(), "benchmark": None, "estimand": None, "pair": {}})
            if out[c]["benchmark"] is None:
                out[c]["components"].add(s_)
    return out


def spec_problems(s, by: str | None = None) -> list[str]:
    """The check for a spec that names its engine (schema validation, sign-off, the analysis): problems, prefixed."""
    e = s.raw.get("engine")
    ref, cfg = (e.get("ref"), e.get("config") or {}) if isinstance(e, dict) else (e, {})
    if not isinstance(ref, str) or ":" not in ref:
        return []
    raw = dict(s.raw, options=s.raw.get("options") or {})
    out = assess(ref, cfg, raw, signature(getattr(s, "base", None), by), base=getattr(s, "base", None))
    return [f"engine benchmarks: {w}" for w in out["why_not"]]


# ------------------------------------------------------------------ sheet and results
def sheet_lines(raw: dict, candidates: list | None) -> list[str]:
    """The sign-off sheet's section: each departure the spec declares, with what the candidates' records show, and
    the benchmarks reported but not gating."""
    deps = [d for d in raw.get("engine_departures") or [] if isinstance(d, dict)]
    rows = {(r.get("name"), d.get("benchmark") or d.get("component")): d
            for r in candidates or [] for d in r.get("departures") or []}
    rep = [(r.get("name"), b) for r in candidates or [] for b in r.get("benchmarks_reported") or []]
    out = []
    if deps:
        out += ["## Engine departures from benchmark evidence",
                "Signing as the owner accepts that the engine is used for each component below although its "
                "benchmark against the trial is not in band, or no benchmark covers it; a lead's signature (an "
                "unattended run) accepts it provisionally, listed as such in the run's results for the owner's review."]
        for d in deps:
            key = d.get("benchmark") or d.get("component")
            seen = rows.get((d.get("engine"), key))
            what = (f" Covers {', '.join(seen['components'])}; the record shows {seen['benchmark_status']}; role: "
                    f"{ROLE_MEANING.get(seen.get('role'), seen.get('role'))}." if seen
                    else " Not needed by any candidate engine's record, or its decision test does not vary the effect.")
            out.append(f"- **{key}** (engine {d.get('engine')}): {d.get('reason')} (decision test "
                       f"{d.get('decision_test')}).{what}")
        out.append("")
    if rep:
        out += ["## Benchmarks reported, not gating", ""]
        out += [f"- {b['id']} (engine {n}): {b.get('status')}; {b['why']}." for n, b in rep] + [""]
    return out


def results_lines(raw: dict, run_dir: str | None = None) -> list[str]:
    """results.md: the signed departures, as declared limitations, and the reported cost benchmarks."""
    import json
    deps = [d for d in raw.get("engine_departures") or [] if isinstance(d, dict)]
    rep = []
    try:
        ch = json.load(open(os.path.join(run_dir, "engine_choice.json"))) if run_dir else {}
        ref = (ch.get("engine") or {}).get("ref")
        rep = next((r.get("benchmarks_reported") or [] for r in ch.get("candidates") or [] if r.get("ref") == ref), [])
    except (OSError, ValueError, AttributeError):
        pass
    out = []
    sig = signature(run_dir) if deps else None
    if sig == "provisional_lead":
        out += ["## Provisional engine departures (signed by the lead; not reviewed by the owner)", "",
                "This run was signed by its lead (`--signoff lead`), so each departure below is provisional: the owner "
                "has not accepted it. The engine was used for components whose benchmark against the trial is not in "
                "band, or that no benchmark covers. The owner confirms a departure by signing the spec in a new run, "
                "or overturns it by removing the entry:", ""]
    elif sig == "signed":
        out += ["## Declared engine departures (signed by the owner in the spec)", "",
                "The engine was used for components whose benchmark against the trial is not in band, or that no "
                "benchmark covers. A held-out benchmark's result stands as validation (no parameter was tuned toward "
                "it); a fit target out of band means the engine's fit missed it:", ""]
    elif deps:          # Codex r1 of #313 (P2): never attributed to the owner without the owner's signature
        out += ["## Engine departures declared in the spec (no current sign-off counts them)", "",
                "The spec declares these departures, but neither the owner's nor a lead run's signature of the spec as "
                "it now stands covers them:", ""]
    if deps:            # Codex r1 of #313 (P1): every heading lists its departures
        out += [f"- {d.get('benchmark') or d.get('component')} (engine {d.get('engine')}): {d.get('reason')} "
                f"(decision test {d.get('decision_test')})." for d in deps] + [""]
    if rep:
        out += ["Cost-per-outcome benchmarks reported, not gating (the spec prices these components itself): "
                + "; ".join(f"{b['id']} {b.get('status')}" for b in rep) + ".", ""]
    return out


# ------------------------------------------------------------------ self-test
def _self_test() -> int:
    fails = []

    def ok(c, m):
        print(("PASS " if c else "FAIL ") + m)
        if not c:
            fails.append(m)

    eng = os.path.join(ROOT, "toolkit", "engines")
    for name in sorted(os.listdir(eng)):
        d = os.path.join(eng, name)
        pp = os.path.join(d, "benchmarks", "pack.yaml")
        if not os.path.exists(pp):
            continue
        pack = yaml.safe_load(open(pp)) or {}
        ids = [b["id"] for b in pack.get("benchmarks") or []]
        doc, bad = load(os.path.join(d, FILE))
        miss = [i for i in ids if i not in ((doc or {}).get("benchmarks") or {})]
        extra = [i for i in ((doc or {}).get("benchmarks") or {}) if i not in ids]
        card = yaml.safe_load(open(os.path.join(d, "card.yaml"))) or {}
        ok(doc is not None and not bad and not miss and not extra and doc.get("engine") == card.get("name"),
           f"BC1 {name}: {FILE} is for this engine and maps every benchmark of its pack and no other ({bad[:2]}, "
           f"missing {miss}, extra {extra})")
        comps = set(card.get("components") or {})
        named = {c for e in (doc or {}).get("benchmarks", {}).values() for c in (e.get("covers") or {})}
        named |= set((doc or {}).get("components_without_benchmark") or {})
        named |= set((doc or {}).get("effects_from_spec") or {}) - {"*"}
        ok(named <= comps, f"BC2 {name}: every component the coverage names is a card component ({named - comps})")
        drv = {b["id"]: sorted(set((b["estimand"].get("costs") or {})) | set(b["estimand"].get("costs_num") or {}))
               for b in pack.get("benchmarks") or [] if b["estimand"].get("type") == "cost_per_outcome"}
        got = {i: sorted(e.get("cost_drivers") or []) for i, e in (doc or {}).get("benchmarks", {}).items()
               if e.get("estimand") == "cost_per_outcome"}
        ok(drv == got, f"BC2b {name}: each cost benchmark's cost_drivers are the pack's priced drivers ({drv}, {got})")
        # an interaction entry says which component its arms rescale: the one a11 adds to a10 (the increment a11 / a10)
        arms = pack.get("arms") or {}
        bad_r = []
        for b in pack.get("benchmarks") or []:
            e = (doc or {}).get("benchmarks", {}).get(b["id"]) or {}
            if b["estimand"].get("type") == "interaction_or":
                a10 = (arms.get(b["estimand"]["a10"]) or {}).get("package") or {}
                a11 = (arms.get(b["estimand"]["a11"]) or {}).get("package") or {}
                want = sorted(k for k, v in a11.items() if a10.get(k) != v and v not in
                              ((doc or {}).get("absent_values") or {}).get(k, []))
                if [e.get("rescaled")] != want:
                    bad_r.append((b["id"], e.get("rescaled"), want))
        ok(not bad_r, f"BC2c {name}: each interaction entry's rescaled component is the one its arms rescale ({bad_r})")
    ok(problems({"engine": "x", "benchmarks": {"A": {"covers": {}}}}) != [],
       "BC3 a benchmark covering nothing without saying why is refused")
    ok(problems({"engine": "x", "benchmarks": {"A": {"covers": {"c": [1]}, "estimand": "vibes"}}}) != [],
       "BC4 an unknown estimand is refused")
    cov = {"engine": "e", "benchmarks": {"I": {"covers": {"p": [1], "q": [1]}, "match": "all",
                                               "estimand": "interaction"},
                                         "P": {"covers": {"p": [1]}, "estimand": "effect_vs_none"},
                                         "Q": {"covers": {"q": [1]}, "estimand": "effect_vs_none"}}}
    rows = [{"id": "I", "status": "out_of_band"}, {"id": "P", "status": "in_band"}, {"id": "Q", "status": "in_band"}]
    rec = lambda: (rows, None)  # noqa: E731
    both = {"options": {"engine_map": {"sp": {"p": 1}, "sq": {"q": 1}}, "packages": {"generate": True}}}
    excl = {"options": {"engine_map": {"sp": {"p": 1}, "sq": {"q": 1}},
                        "components": {"sp": {"group": "g"}, "sq": {"group": "g"}}, "packages": {"generate": True}}}
    ok(gate(cov, [], "e", {"options": {"engine_map": {"sp": {"p": 1}}}}, rec, [], "unsigned")["why_not"] == [],
       "BC5 an interaction benchmark (match all) does not apply when only one of its components is used")
    ok([b["id"] for b in gate(cov, [], "e", both, rec, [], "unsigned")["blocking"]] == ["I"],
       "BC6 it applies when a package can hold both")
    ok(gate(cov, [], "e", excl, rec, [], "unsigned")["why_not"] == [],
       "BC6c it does not apply when no package holds both (mutually exclusive alternatives)")
    ok(gate(None, [], "e", both, rec, [], "unsigned", pack=None)["why_not"] == [] and
       gate(None, [], "e", both, rec, [], "unsigned", pack={"benchmarks": [{"id": "I"}]})["why_not"] != [],
       "BC7 no coverage file: refused when the engine has a benchmark pack, whatever the card copies")
    ok("not 'f'" in " ".join(gate(cov, [], "f", both, rec, [], "unsigned")["why_not"]),
       "BC7b a coverage file for another engine is refused")
    dup = lambda: (rows + [{"id": "I", "status": "in_band"}], None)  # noqa: E731
    ok(any("twice" in w for w in gate(cov, [], "e", both, dup, [], "unsigned")["why_not"]),
       "BC7c a record listing a benchmark id twice is refused (a passing row cannot hide a failing one)")
    ok(any("pack" in w for w in gate(cov, [], "e", both, rec, [], "unsigned", pack={"benchmarks": [{"id": "I"}, {"id": "P"}]})["why_not"]),
       "BC7d coverage ids must equal the pack's")
    dep = {"engine": "e", "benchmark": "I", "reason": "why", "decision_test": "DT"}
    md = "\n".join(results_lines({"engine_departures": [dep]}))
    ok("Engine departures declared in the spec" in md and "decision test DT" in md and results_lines({}) == []
       and sheet_lines({}, None) == [], "BC8 results.md lists each declared departure (without a sign-off, not as the "
                                        "owner's); nothing when there is none")
    ok(any("decision_test" in p for p in departure_problems({"engine_departures": [dict(dep, decision_test="X")],
                                                             "analysis": {"decision_tests": [{"id": "DT"}]}}))
       and any("unknown field" in p for p in departure_problems({"engine_departures": [
           dict(dep, no_decision_test_because="none")], "analysis": {"decision_tests": [{"id": "DT"}]}})),
       "BC9 a departure must name an existing decision test; no reason-for-none escape")
    # D2 (owner default, autonomy 1B-iii): under --signoff lead a departure counts, as provisional_lead
    yes = lambda *a: (True, "")  # noqa: E731
    gp = gate(cov, [], "e", both, rec, [dep], "provisional_lead", runs=yes)
    gu = gate(cov, [], "e", both, rec, [dep], "unsigned", runs=yes)
    ok(gp["why_not"] == [] and [d.get("status") for d in gp["departures"]] == ["provisional_lead"]
       and any("not signed" in w for w in gu["why_not"]),
       f"G_LEAD_PROV_DEP a lead-signed spec's departure counts as provisional_lead; an unsigned one still does not "
       f"({gp['why_not'][:1]}, {gu['why_not'][:1]})")
    _self_test_lead(ok, dep)
    # review round 2: every declared effect parameter exists in the engine version its record is for
    from toolkit.engines.malaria.engine import MalariaEngine
    me = MalariaEngine()
    mdoc, _ = load(os.path.join(eng, "malaria", FILE))
    bad = _param_problems(mdoc, me.describe().version, {x.name for x in me.parameters()})
    ok(not bad and "use_rate" in effect_parameters(mdoc["benchmarks"]["B8"], me.describe().version)
       and "net_kill_shift" not in effect_parameters(mdoc["benchmarks"]["B8"], "0.16")
       and "net_kill_shift" in effect_parameters(mdoc["benchmarks"]["B8"], "0.17"),
       f"BC10 the malaria coverage's effect parameters exist in the engine; net_kill_shift counts from v0.17 ({bad})")
    _self_test_posterior(ok, cov, both)
    # BE15 (docs/design/agent-built-engines.md §4.2): built coverage policy refuses effects_from_spec,
    # ignores posterior_trained exemption, and blocks any out_of_band or uncovered component without a departure
    cov_efs = dict(cov, effects_from_spec={"y": "spec supplied"})
    g_reg_efs = gate(cov_efs, [], "e", both, rec, [], "unsigned", policy="registered")
    g_built_efs = gate(cov_efs, [], "e", both, rec, [], "unsigned", policy="built")
    g_built_oob = gate(cov, [], "e", both, rec, [], "unsigned", trained={"I": "dI"}, policy="built")
    ok((not any("effects_from_spec" in w for w in g_reg_efs["why_not"]))
       and any("effects_from_spec" in w for w in g_built_efs["why_not"])
       and any("I" in w and "out_of_band" in w for w in g_built_oob["why_not"]),
       f"BE15 policy='built' refuses effects_from_spec and blocks out-of-band trial without departure "
       f"(efs={g_built_efs['why_not'][:1]}, oob={g_built_oob['why_not'][:1]})")
    if fails:
        print(f"FAILED: {len(fails)} case(s)")
        return 1
    print("OK: all self-test cases passed.")
    return 0


def _self_test_lead(ok, dep):
    """G_LEAD_SIG, G_LEAD_RESULTS (D2): a lead's signature of the unchanged spec is "provisional_lead"; results.md
    names such departures as provisional, the lead's, not reviewed by the owner."""
    import json
    import tempfile
    from toolkit.spec import signoff
    with tempfile.TemporaryDirectory() as d:
        sp = os.path.join(d, signoff.SPEC)
        open(sp, "w").write("question: q\n")
        sha = hashlib.sha256(open(sp, "rb").read()).hexdigest()
        rec = lambda by: json.dump({"signed_by": by, "sha256": {signoff.SPEC: sha}},  # noqa: E731
                                   open(os.path.join(d, signoff.SPEC_SIGNOFF), "w"))
        rec("lead")
        owner_run = signature(d)                  # no run_state.json: not a lead run (Codex r1 of #313, P1)
        json.dump({"signoff": "owner"}, open(os.path.join(d, "run_state.json"), "w"))
        owner_run = owner_run == "unsigned" and signature(d) == "unsigned"
        json.dump({"signoff": "lead"}, open(os.path.join(d, "run_state.json"), "w"))
        lead, lead_md = signature(d), "\n".join(results_lines({"engine_departures": [dep]}, d))
        rec("owner")
        owner, owner_md = signature(d), "\n".join(results_lines({"engine_departures": [dep]}, d))
        rec("lead")
        open(sp, "a").write("# edited\n")
        edited, edited_md = signature(d), "\n".join(results_lines({"engine_departures": [dep]}, d))
        lead_by = signature(d, by="lead")
    ok(owner_run, "G_LEAD_OWNER_RUN a lead's record in a run that is not a --signoff lead run credits nothing")
    ok(lead == "provisional_lead" and owner == "signed" and edited == "unsigned"
       and lead_by == "provisional_lead" and signature(None, by="lead") == "unsigned"
       and signature(None, by="owner") == "proposed",
       f"G_LEAD_SIG a lead's signature of the unchanged spec is provisional_lead; the owner's is signed; an edited "
       f"spec counts none ({lead}, {owner}, {edited})")
    ok("Provisional engine departures" in lead_md and "not reviewed" in lead_md and "owner" in lead_md
       and "decision test DT" in lead_md and "Provisional" not in owner_md and "signed by the owner" in owner_md
       and "signed by the owner" not in edited_md and "decision test DT" in edited_md,
       "G_LEAD_RESULTS results.md lists a lead's departures as provisional, not reviewed by the owner; an unsigned "
       "spec's are never attributed to the owner")


def _self_test_posterior(ok, cov, both):
    """BC11-BC16 (owner, 19 Nov): a benchmark a declared posterior's fit trains on takes its status from the fit's
    verified chosen point, when the fit verified it against the same declaration the record is bound to; a held-out
    one gates on the record (and accepts a signed departure) as before."""
    import hashlib
    import tempfile
    try:
        bad = [{"id": "I", "status": "out_of_band", "band_sha256": "dI"},
               {"id": "P", "status": "out_of_band", "band_sha256": "dP"},
               {"id": "Q", "status": "in_band", "band_sha256": "dQ"}]
        rec = lambda: (bad, None)  # noqa: E731
        g0 = gate(cov, [], "e", both, rec, [], "unsigned")
        g1 = gate(cov, [], "e", both, rec, [], "unsigned", trained={"I": "dI"})
        ok(sorted(b["id"] for b in g0["blocking"]) == ["I", "P"] and [b["id"] for b in g1["blocking"]] == ["P"]
           and g1["status_source"] == {"I": "posterior_chosen_point", "P": "results.yaml", "Q": "results.yaml"}
           and g0["status_source"] == {"I": "results.yaml", "P": "results.yaml", "Q": "results.yaml"},
           f"BC11 a trained benchmark takes its status from the posterior's chosen point, a held-out one from the "
           f"record; the output records each status source: {g1['blocking']} {g1.get('status_source')}")
        g1b = gate(cov, [], "e", both, rec, [], "unsigned", trained={"I": "another declaration"})
        ok(sorted(b["id"] for b in g1b["blocking"]) == ["I", "P"] and g1b["status_source"]["I"] == "results.yaml",
           f"BC11b (Codex r1) a trained benchmark verified against another declaration (same id, other band, arms or "
           f"setting) gates on the record: {g1b['blocking']}")
        dep = {"engine": "e", "benchmark": "P", "reason": "why", "decision_test": "DT"}
        g2 = gate(cov, [], "e", both, rec, [dep], "signed", trained={"I": "dI"}, runs=lambda *a: (True, ""))
        g3 = gate(cov, [], "e", both, rec, [dep], "unsigned", trained={"I": "dI"}, runs=lambda *a: (True, ""))
        ok(g2["why_not"] == [] and [d["benchmark"] for d in g2["departures"]] == ["P"] and g3["blocking"],
           f"BC12 a held-out benchmark out of band still needs an owner-signed departure: {g2['why_not']} "
           f"{g3['blocking']}")
    except Exception as e:  # noqa: BLE001 -- a failing case, not a crash of the self-test
        ok(False, f"BC11-BC12 ({type(e).__name__}: {e})")
    from toolkit.engines import effect_fit as EF
    from toolkit.engines.benchmark_sources import band_digest
    from toolkit.spec import schema
    base = EF._fixture_pack()
    decl = {b["id"]: b for b in base["benchmarks"]}
    with tempfile.TemporaryDirectory() as d:
        p = schema.toy_spec(d)
        raw = yaml.safe_load(open(p))
        rows = [{"eff_a": 0.3 + 0.01 * i, "eff_b": 0.2 + 0.01 * i} for i in range(12)]
        f = os.path.join(d, "nef.yaml")
        EF._fixture_placeholder(f, schema.load(p).engine(), rows, {"eff_a": [0, 1], "eff_b": [0, 1]})
        replayed = sorted(EF._pack_bands(base))
        t0, t1 = replayed[0], replayed[1]
        held = next(k for k in decl if k not in replayed)     # a real benchmark the replay does not check (Codex r3)

        def good(doc):
            doc["plan"].update(targets_train=[t0, t1, held, "not_a_replayed_target"], held_out_untouched=[t1])
            doc.setdefault("target_digests", {})[held] = band_digest(decl[held], base)

        def signed(edit):
            doc = yaml.safe_load(open(f))
            edit(doc)
            yaml.safe_dump(doc, open(os.path.join(d, "nef2.yaml"), "w"), sort_keys=False)
            return {"path": "nef2.yaml", "sha256": hashlib.sha256(open(os.path.join(d, "nef2.yaml"), "rb").read())
                    .hexdigest()}
        none = {k: v for k, v in raw.items() if k != "uncertainty"} | {
            "uncertainty": {k: v for k, v in raw["uncertainty"].items() if k != "net_effect_posterior"}}
        cases = {"none": lambda: none,
                 "good": lambda: dict(raw, uncertainty=dict(raw["uncertainty"], net_effect_posterior=signed(
                     good))),
                 "bad": lambda: dict(raw, uncertainty=dict(raw["uncertainty"], net_effect_posterior={
                     "path": "nef.yaml", "sha256": "0" * 64}))}
        res = {}
        for label, mk in cases.items():
            try:
                r = mk()
                res[label] = posterior_trained(r, r["engine"]["ref"], r["engine"].get("config"), d)
            except Exception as e:  # noqa: BLE001
                res[label] = (None, f"{type(e).__name__}: {e}")
        ok(res["none"] == (None, None), f"BC13 without a posterior nothing is trained: {res['none']}")
        ok(res["good"] == ({t0: band_digest(decl[t0], base)}, None),
           f"BC14 the trained benchmarks are the file's targets_train, less any it lists as held out, that the "
           f"loader's replay verified the chosen point on, each with its declaration's digest: {res['good']}")
        ok(res["bad"][0] is None and "net_effect_posterior does not load" in str(res["bad"][1]),
           f"BC15 a declared posterior that does not load fails closed: {res['bad']}")
        # Codex r2: the declaration digest is the one the fit recorded when it ran; a fit file without it, or whose
        # recorded digest is not the current declaration's (same id and band, other arms), trains nothing on that id
        got17 = {}
        for label, edit in (("no record", lambda doc: (doc["plan"].update(targets_train=[t0]),
                                                      doc.pop("target_digests", None))),
                            ("stale", lambda doc: (doc["plan"].update(targets_train=[t0]),
                                                   doc.setdefault("target_digests", {}).update({t0: "0" * 64})))):
            r = dict(raw, uncertainty=dict(raw["uncertainty"], net_effect_posterior=signed(edit)))
            try:
                got17[label] = posterior_trained(r, r["engine"]["ref"], r["engine"].get("config"), d)
            except Exception as e:  # noqa: BLE001
                got17[label] = (None, f"{type(e).__name__}: {e}")
        ok(got17["no record"] == ({}, None) and got17["stale"] == ({}, None),
           f"BC17 a fit that did not record its target's declaration digest, or recorded another one, trains nothing "
           f"on it: {got17}")
        try:            # Codex r1: the toy-engine exemption does not skip loading a declared posterior (r3: a
            r = cases["bad"]()           # raise is a failing case, not the result)
            got = assess(r["engine"]["ref"], r["engine"].get("config"), r, "unsigned", base=d)
        except Exception as e:  # noqa: BLE001
            got = {"why_not": [], "raised": f"{type(e).__name__}: {e}"}
        ok(any("net_effect_posterior does not load" in w for w in got["why_not"]) and "raised" not in got,
           f"BC16 an engine whose declared posterior does not load is not eligible, toy engines included: "
           f"{got['why_not'][:1]} {got.get('raised', '')}")
    try:                # Codex r3: a malformed uncertainty section is not a posterior and does not raise here
        got18 = posterior_trained({"uncertainty": 1}, "x:y", None, None)
    except Exception as e:  # noqa: BLE001
        got18 = f"{type(e).__name__}: {e}"
    ok(got18 == (None, None), f"BC18 a malformed uncertainty section declares no posterior: {got18}")
    # Codex r3: fit() records target_digests matching the pack file's declarations
    dcl, pk, _cv, _ver = EF.pack_files(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                    "malaria", "benchmarks", "effect_fit.yaml"))
    td = EF.target_digests(dcl, pk)
    ok(set(td) == set(dcl["targets"]) | set(dcl.get("monitor") or [])
       and all(isinstance(v, str) and len(v) == 64 for v in td.values())
       and '"target_digests": tdig' in open(EF.__file__).read(),
       "BC19 the fit writes the digests of the pack it evaluated, which a normal fit shares with the pack file")
    # BC20 (PR 18): an out-of-band benchmark message explicitly names `benchmark: <id>` and flags a mismatched
    # `component:` departure that only covers uncovered components.
    cov20 = {
        "engine": "built:toy_a8",
        "absent_values": {"c_a": [0]},
        "benchmarks": {"B1": {"covers": {"c_a": [1]}, "estimand": "effect_vs_none", "effect_parameters": ["p1"]}},
    }
    raw20 = {"options": {"components": {"c_a": {}}, "packages": {"generate": True}, "engine_map": {"c_a": {"c_a": 1}}}}
    rows20 = [{"id": "B1", "metric": "m", "role": "held_out", "status": "out_of_band", "computed": 0.5, "band": [0.1, 0.3]}]
    g20 = gate(
        cov20, [], "built:toy_a8", raw20, lambda: (rows20, None),
        [{"engine": "built:toy_a8", "component": "c_a", "reason": "wrong key", "decision_test": "DT1"}],
        "provisional_lead", policy="built",
    )
    w20 = " ".join(g20.get("why_not") or [])
    ok("naming benchmark: B1" in w20 and "only cover uncovered components" in w20 and "declare benchmark: 'B1'" in w20,
       f"BC20 out-of-band benchmark explicitly names benchmark: <id> and flags component: mismatch ({w20[:220]})")


if __name__ == "__main__":
    if "--self-test" in sys.argv:
        sys.exit(_self_test())
    print(__doc__)
    sys.exit(2)
