#!/usr/bin/env python3
"""Parameter priors and the uncertainty draw plan (v2 workstream D note, §2.4 and §3.2).

    python3 toolkit/spec/priors.py --plan <decision_spec.yaml>    # prints the draw plan (every source)
    python3 toolkit/spec/priors.py --self-test

A `prior` parameter has a published range, a distribution and a citation, and is drawn in every
uncertainty draw ("non-identified parameters stay at their declared range, never fixed"). Two
places declare priors:

  engine-card priors  `priors.yaml` beside the engine module (or the engine's `priors_path`). It is
                      card metadata, not engine code: the engine's code fingerprint, its parameter
                      table and toolkit/engines/contract.py are unchanged, so no benchmark re-stamp.
                          priors:   {name: {dist, range: [lo, hi], source, verified, note}}
                          fixed:    {name: why it stays fixed (no published range, a normative standard, ...)}
                          settings: [names]       numerical settings and structural switches (not uncertain)
                          not_exposed: {name: why} quantities that are module constants, not parameters
                      Every engine parameter of kind `fixed` must be a prior, have a fixed reason or be a
                      setting (no silent defaults). A prior's parameter must be of kind `fixed` on the
                      engine, and its point value must lie in its range.
  spec priors         `uncertainty.priors: {name: {dist, range, source, verified}}` in the signed spec,
                      for engine parameters of kind `scenario` (for example an achieved coverage) or a
                      `fixed` parameter the card gives no prior. A scenario parameter without one is held
                      at its value, and the interval label says so.
  spec values         `engine_parameters.<name>` (toolkit/spec/engine_parameters.py) sets a parameter's
                      point value. With `range` and `dist` it is a prior over that range, with the mode of a
                      triangular prior at the spec value (origin `spec_value`); it replaces a card prior.
                      Without, it is held fixed at the spec value (a card prior on it is not drawn) and the
                      label names it apart: "held fixed at the spec value".

Distributions are bounded, so the emulator design box (toolkit/analysis/batch.py) spans every draw:
`uniform`, `loguniform` and `triangular` (mode at the engine's point value). A prior is drawn unless
the spec excludes it by name (`uncertainty.excluded: [{parameter, reason}]`) or excludes the kind
(`{kind: priors, reason}`); either way the label names what is fixed. The calibration does not
condition on these parameters (it moves only its own attribute or parameters), so each is
`prior_dominated` (contraction 0): it gets an automatic `prior_range` decision test and is named in
the interval label. Nothing here names a disease.
"""
from __future__ import annotations

import inspect
import math
import os
import sys
from dataclasses import dataclass, asdict

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
from toolkit.engines.contract import ParamSpec, ToyEngine, resolve_params, Outcomes  # noqa: E402

PRIORS_FILE = "priors.yaml"
DISTS = ("uniform", "loguniform", "triangular")
SPEC_PRIOR_KINDS = ("scenario", "fixed")
PRIOR_STREAM = 7          # the priors' own random stream: adding a prior does not reshuffle the other sources


@dataclass
class Prior:
    name: str
    value: float          # the engine's point value (the mode of a triangular prior)
    lo: float
    hi: float
    dist: str
    source: str
    verified: str = "unverified"
    origin: str = "engine_card"      # engine_card | spec
    kind: str = "fixed"              # the engine's parameter kind
    units: str = ""
    note: str = ""

    def sample(self, rng) -> float:
        if self.dist == "uniform":
            return float(rng.uniform(self.lo, self.hi))
        if self.dist == "loguniform":
            return float(math.exp(rng.uniform(math.log(self.lo), math.log(self.hi))))
        return float(rng.triangular(self.lo, min(max(self.value, self.lo), self.hi), self.hi))


def priors_path(engine) -> str | None:
    p = getattr(engine, "priors_path", None)
    if p:
        return p
    try:
        return os.path.join(os.path.dirname(os.path.abspath(inspect.getfile(type(engine)))), PRIORS_FILE)
    except (TypeError, OSError):
        return None


def _isnum(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def _check_prior(name, d, ps: ParamSpec, where) -> tuple[Prior | None, list[str]]:
    bad = []
    if not isinstance(d, dict):
        return None, [f"{where}.{name}: a mapping {{dist, range, source}}"]
    rng, dist, src = d.get("range"), d.get("dist"), str(d.get("source") or "").strip()
    if dist not in DISTS:
        bad.append(f"{where}.{name}: dist {dist!r} not in {DISTS}")
    if not (isinstance(rng, list) and len(rng) == 2 and all(_isnum(x) for x in rng) and rng[0] < rng[1]):
        return None, bad + [f"{where}.{name}: range [lo, hi] with lo < hi"]
    if not src:
        bad.append(f"{where}.{name}: source (the citation of the range) is empty")
    if dist == "loguniform" and rng[0] <= 0:
        bad.append(f"{where}.{name}: a loguniform range must be positive")
    if not rng[0] <= ps.value <= rng[1]:
        bad.append(f"{where}.{name}: the engine's point value {ps.value:g} is outside the range {rng}")
    if bad:
        return None, bad
    return Prior(name, float(ps.value), float(rng[0]), float(rng[1]), dist, src, str(d.get("verified", "unverified")),
                 kind=ps.kind, units=ps.units, note=str(d.get("note") or "")), []


def load_card(engine) -> dict:
    """{priors, fixed, settings, not_exposed, path, problems} from the engine's priors.yaml (empty when there is none)."""
    out = {"priors": {}, "fixed": {}, "settings": [], "not_exposed": {}, "path": None, "problems": []}
    # an engine whose priors are its spec configuration (engine.config, signed with the spec) gives them itself,
    # in the same format, through priors_doc() (the package-rate engine's trial_priors mode)
    doc = engine.priors_doc() if callable(getattr(engine, "priors_doc", None)) else None
    if doc is not None:
        out["path"] = "engine.config"
    else:
        p = priors_path(engine)
        if not p or not os.path.exists(p):
            return out
        out["path"] = p
        try:
            doc = yaml.safe_load(open(p)) or {}
        except (OSError, yaml.YAMLError) as e:
            out["problems"].append(f"engine priors {p}: unreadable ({e})")
            return out
    specs = {q.name: q for q in engine.parameters()}
    for name, d in (doc.get("priors") or {}).items():
        ps = specs.get(name)
        if ps is None:
            out["problems"].append(f"prior_target_not_parameter: engine priors: {name} is not an engine parameter")
            continue
        if ps.kind not in ("fixed", "scenario"):
            out["problems"].append(f"engine priors: {name} is of kind {ps.kind}; only a fixed parameter (or a scenario "
                                   "parameter) takes a card prior")
            continue
        pr, bad = _check_prior(name, d, ps, "engine priors")
        out["problems"] += bad
        if pr:
            out["priors"][name] = pr
    out["fixed"] = {str(k): str(v or "").strip() for k, v in (doc.get("fixed") or {}).items()}
    out["settings"] = [str(x) for x in doc.get("settings") or []]
    out["not_exposed"] = {str(k): str(v or "") for k, v in (doc.get("not_exposed") or {}).items()}
    for k in list(out["fixed"]) + out["settings"]:
        if k not in specs:
            out["problems"].append(f"engine priors: {k} (fixed or settings) is not an engine parameter")
        elif k in out["priors"]:
            out["problems"].append(f"engine priors: {k} is both a prior and fixed")
    out["problems"] += [f"engine priors: fixed parameter {k} has no reason" for k, v in out["fixed"].items() if not v]
    listed = set(out["priors"]) | set(out["fixed"]) | set(out["settings"]) | set((doc.get("priors") or {}))
    for k, ps in specs.items():
        if ps.kind == "fixed" and k not in listed:
            out["problems"].append(f"engine priors: fixed parameter {k} is neither a prior, nor fixed with a reason, nor a "
                                   "setting (no silent defaults)")
    return out


def excluded_parameters(u: dict) -> dict:
    return {str(x["parameter"]): str(x.get("reason") or "").strip() for x in (u.get("excluded") or [])
            if isinstance(x, dict) and "parameter" in x}


def kind_excluded(u: dict, kind: str) -> str | None:
    for x in u.get("excluded") or []:
        if isinstance(x, dict) and x.get("kind") == kind:
            return str(x.get("reason") or "").strip()
    return None


def spec_priors(u: dict, engine, card: dict, bound: dict | None = None, declared=()) -> tuple[dict, list[str]]:
    """`bound`: the unit attributes the spec binds to data columns ({attribute: column}); a prior on one is refused
    with its own explanation (docs/design/v2-derived-inputs.md §3.4). `declared`: the parameters whose value the spec
    sets (engine_parameters); a prior on one is refused there (toolkit/spec/engine_parameters.py), not drawn."""
    specs = {q.name: q for q in engine.parameters()}
    out, bad = {}, []
    sp = u.get("priors") or {}
    if not isinstance(sp, dict):
        return {}, ["uncertainty.priors: a mapping {parameter: {dist, range, source}}"]
    for name, d in sp.items():
        if name in declared:
            continue
        ps = specs.get(name)
        if ps is None:
            why = (f"; it is a unit attribute bound to data column {bound[name]}: declare that column's uncertainty "
                   "where it arises, as the observation of a latent quantity through a source with a frame and a "
                   "bias model (v2d §3.4)" if name in (bound or {}) else "")
            bad.append(f"prior_target_not_parameter: uncertainty.priors: {name} is not an engine parameter{why}")
            continue
        if ps.kind not in SPEC_PRIOR_KINDS:
            bad.append(f"uncertainty.priors: {name} is of kind {ps.kind}; a spec prior is for a scenario or fixed parameter")
            continue
        if name in card["priors"]:
            bad.append(f"uncertainty.priors: {name} already has an engine-card prior")
            continue
        pr, b = _check_prior(name, d, ps, "uncertainty.priors")
        bad += b
        if pr:
            pr.origin = "spec"
            out[name] = pr
    return out, bad


def spec_value_priors(spec, engine) -> dict:
    """{name: Prior} for the spec values that declare a range (engine_parameters: {value, range, dist}): drawn over
    that range, the mode of a triangular prior at the spec value (toolkit/spec/engine_parameters.py checks them)."""
    from dataclasses import replace
    from toolkit.spec import engine_parameters as PV
    specs = {q.name: q for q in engine.parameters()}
    out = {}
    for n, e in PV.declared(spec).items():
        if not isinstance(e, dict) or e.get("range") is None or n not in specs or not _isnum(e.get("value")):
            continue
        pr, _bad = _check_prior(n, {"dist": e.get("dist"), "range": e.get("range"), "source": e.get("source")},
                                replace(specs[n], value=float(e["value"])), PV.FIELD)
        if pr:
            pr.verified, pr.origin = str(e.get("verified", "unverified")), "spec_value"
            out[n] = pr
    return out


def all_priors(spec, engine, card: dict, sp: dict) -> dict:
    """Every declared prior: the card's and the spec's, minus the parameters whose value the spec sets, plus the spec
    values that declare a range (a spec value replaces the card prior: held fixed without a range)."""
    from toolkit.spec import engine_parameters as PV
    names = set(PV.declared(spec))
    out = {k: v for k, v in dict(card["priors"], **sp).items() if k not in names}
    out.update(spec_value_priors(spec, engine))
    return out


def _same_comp_val(a, b) -> bool:
    if isinstance(a, bool) or isinstance(b, bool):
        return bool(a) is bool(b) if (isinstance(a, bool) and isinstance(b, bool)) else False
    try:
        return float(a) == float(b)
    except (TypeError, ValueError):
        return str(a) == str(b)


def _static_requested_coupled_priors(spec, eng, drawn_priors: dict, cal_params: set[str]) -> tuple[list[str], str | None]:
    """Static pre-build coupling check for `RequestedEngine`: catch intervention priors whose owning component
    is active in any `calibration.targets.csv` package right at `SPEC` (before spending budget on `ENGINE_BUILD`)."""
    dep = {n for n in drawn_priors if n in cal_params}
    build_decl = getattr(eng, "build_decl", None)
    req = (build_decl.get("request") if isinstance(build_decl, dict) else None) or {}
    comp_specs = req.get("components") if isinstance(req.get("components"), dict) else {}
    di_raw = req.get("decision_inputs") if isinstance(req.get("decision_inputs"), dict) else {}
    if not comp_specs or not di_raw:
        return sorted(dep), None
    try:
        from toolkit.analysis import panel_targets as PT
        rows = PT.read_targets(spec)
    except Exception as e:  # noqa: BLE001 -- fail closed on unreadable targets
        return sorted(drawn_priors), f"prior coupling check could not read calibration targets ({type(e).__name__}: {e})"
    if not rows:
        return sorted(drawn_priors), None
    pkgs = spec.packages()
    active_comps: set[str] = set()
    for pkg_id in {str(r["package"]) for r in rows}:
        if pkg_id not in pkgs:
            continue
        epkg = spec.engine_package(pkgs[pkg_id])
        for cname, cspec in comp_specs.items():
            if not isinstance(cspec, dict) or "absent" not in cspec:
                continue
            val = epkg.get(cname, cspec["absent"])
            if not _same_comp_val(val, cspec["absent"]):
                active_comps.add(str(cname))
    if active_comps:
        for cname in active_comps:
            spec_or_items = di_raw.get(cname)
            items = spec_or_items if isinstance(spec_or_items, list) else (
                spec_or_items.get("inputs") if isinstance(spec_or_items, dict) else []
            )
            for item in items or []:
                if isinstance(item, dict) and item.get("kind") == "parameter":
                    pname = str(item.get("name") or "")
                    if pname in drawn_priors:
                        dep.add(pname)
    return sorted(dep), None


def _calibration_dependent_priors(spec, eng, drawn_priors: dict) -> tuple[list[str], str | None]:
    """Return `(coupled_names, probe_error)` for the subset of `drawn_priors` that affect baseline calibration targets
    under `likelihood`/`posterior` calibration. A prior that leaves every baseline calibration target strictly invariant
    across its `[lo, hi]` support (e.g. intervention efficacy/waning/uptake absent from calibration target packages) is
    mathematically independent of the calibration likelihood (`p(theta_cal, theta_int | y) = p(theta_cal | y) p(theta_int)`)
    and may be drawn jointly in PSA without contradicting the data. Fails closed with an explicit error if targets
    cannot be probed."""
    if not drawn_priors:
        return [], None
    cal = spec.raw.get("calibration") or {}
    cal_params = set(cal.get("parameters") or ())
    t = cal.get("targets") if isinstance(cal.get("targets"), dict) else {}
    csv_rel = t.get("csv")
    if not isinstance(csv_rel, str) or not csv_rel.strip():
        return sorted(drawn_priors), None
    from toolkit.analysis import observed_targets as OT
    if OT.applies(spec):
        return sorted(drawn_priors), None
    # Pre-build placeholder (`engine: {build: ...}` before ENGINE_BUILD): statically refuse calibrated params and
    # intervention parameters whose owning component is active in calibration target packages; exact numerical
    # independence is verified immediately after ENGINE_ADMIT.
    if type(eng).__name__ == "RequestedEngine" or getattr(eng, "is_placeholder", False):
        return _static_requested_coupled_priors(spec, eng, drawn_priors, cal_params)
    try:
        from toolkit.analysis import model as M, panel_targets as PT
        from toolkit.spec import engine_parameters as PV
        rows = PT.read_targets(spec)
        if not rows:
            return sorted(drawn_priors), None
        # Sample at least one row per distinct (package, outcome, age_group), plus first/mid/last, cap 16
        seen_keys: set[tuple[str, str, str]] = set()
        idxs: list[int] = []
        for idx_r, r in enumerate(rows):
            rk = (str(r.get("package") or ""), str(r.get("outcome") or ""), str(r.get("age_group") or "all"))
            if rk not in seen_keys:
                seen_keys.add(rk)
                idxs.append(idx_r)
        for cand_i in (0, len(rows) // 2, len(rows) - 1):
            if cand_i not in idxs:
                idxs.append(cand_i)
        sample_rows = [rows[i] for i in sorted(idxs)[:16]]
        from toolkit.spec import schema as _SCH
        spec_use = _SCH.with_engine(spec, eng) if eng is not None else spec
        dm = M.DirectModel(spec_use, log=lambda *_: None)
        h = spec["horizon"]
        h0, h1 = float(h["start"]), float(h["stop"])
        unique_sims, row_to_sim = PT.sim_plan(sample_rows, h0, h1)
        zrange = cal.get("range")
        z_mid = (0.5 * (float(zrange[0]) + float(zrange[1]))) if (cal.get("attribute") and isinstance(zrange, list) and len(zrange) == 2) else None
        theta0 = PV.params(spec)

        def _pred_vec(th: dict) -> list[float]:
            outs = [dm.run(th, u, z_mid, pkg, hz_obj) for (u, pkg, _t0, _t1, hz_obj) in unique_sims]
            vals = []
            for j, r in enumerate(sample_rows):
                mv = PT.extract_value(outs[row_to_sim[j]], r["outcome"], r.get("age_group", "all"))
                vals.append(float(PT.row_predicted_and_var(r, mv)[0]))
            return vals

        base_vec = _pred_vec(theta0)
        base_vec2 = _pred_vec(theta0)
        tols = [
            max(1e-9 * max(1.0, abs(b1)), 10.0 * abs(b2 - b1))
            for b1, b2 in zip(base_vec, base_vec2)
        ]
        dep: list[str] = []
        for pname, pr in sorted(drawn_priors.items()):
            if pname in cal_params:
                dep.append(pname)
                continue
            moved = False
            for edge in (float(pr.lo), float(pr.hi)):
                v_edge = _pred_vec(dict(theta0, **{pname: edge}))
                for b_v, e_v, tol in zip(base_vec, v_edge, tols):
                    if not (math.isfinite(b_v) and math.isfinite(e_v)) or abs(e_v - b_v) > tol:
                        moved = True
                        break
                if moved:
                    break
            if moved:
                dep.append(pname)
        return dep, None
    except Exception as e:  # noqa: BLE001 -- fail closed with explicit diagnostic when probe fails
        return sorted(drawn_priors), f"prior coupling probe failed ({type(e).__name__}: {e})"


def problems(spec) -> list[str]:
    """Spec-level problems with the priors (needs the engine)."""
    from toolkit.spec import engine_parameters as PV
    eng = spec.engine()
    u = spec.raw["uncertainty"]
    card = load_card(eng)
    from toolkit.spec.schema import data_bound_attributes
    sp, bad = spec_priors(u, eng, card, data_bound_attributes(spec.raw.get("decision_units") or {}),
                          declared=PV.declared(spec))
    bad = card["problems"] + bad
    allp = set(all_priors(spec, eng, card, sp))
    scen = {q.name: q for q in eng.parameters() if q.kind == "scenario"}
    exc = excluded_parameters(u)
    for name, why in exc.items():
        if name not in allp and name not in scen:
            bad.append(f"uncertainty.excluded: parameter {name} has no prior (only a prior parameter, or a scenario "
                       "parameter, is excluded by name)")
        if not why:
            bad.append(f"uncertainty.excluded: parameter {name} needs a reason")
    eff = set(drawn(spec))
    for name, q in sorted(scen.items()):
        # F6 S1-4: a scenario value is a choice, not evidence; it is drawn (its range enters the draws, the emulator
        # design and an automatic decision test) or the spec says by name why it is held fixed. A kind-level exclusion
        # of every prior does not name it (Codex r1 P1)
        if name not in eff and name not in exc:
            bad.append(f"scenario_without_range: engine parameter {name} is a scenario value ({q.value}) with no "
                       f"range the draws use: give it one (uncertainty.priors.{name}: {{dist, range, source}}, a range on "
                       f"its engine_parameters value, or an engine-card prior) and do not exclude the priors kind, so the "
                       "draws vary it and it gets a decision test; or exclude it by name with a reason "
                       "(uncertainty.excluded)")
    inc = [x.get("kind") for x in u.get("sources") or [] if isinstance(x, dict)]
    dr_now = drawn(spec)
    if spec.raw["calibration"].get("method") in ("likelihood", "posterior") and dr_now:
        dep_priors, probe_err = _calibration_dependent_priors(spec, eng, dr_now)
        if probe_err:
            bad.append(f"uncertainty: {probe_err}")
        if dep_priors:
            bad.append(
                f"uncertainty: {spec.raw['calibration']['method']} calibration does not condition on prior draws "
                f"(its fit and covariance hold the priors at their point values), so drawing {dep_priors} would add "
                "variation the baseline calibration targets contradict; exclude those baseline-coupled parameter(s) "
                "by name in uncertainty.excluded with a reason (or move them into calibration.parameters; "
                "calibration-independent intervention/cost priors absent from calibration target packages may stay "
                "drawn). Do NOT switch calibration.method from posterior to likelihood — both reject baseline-coupled "
                "priors (Codex r1 P1-1)"
            )
    if inc and not [k for k in inc if k != "priors"] and not drawn(spec):
        bad.append("uncertainty.sources: priors is the only source and every prior is excluded, so the interval "
                   "draws nothing (Codex r2 P2)")
    if "priors" in inc and not allp:
        bad.append("uncertainty.sources priors: neither the engine card nor the spec declares a prior")
    return bad


def drawn(spec) -> dict:
    """{name: Prior} drawn in every uncertainty draw, in name order (the emulator design's prior inputs)."""
    u = spec.raw["uncertainty"]
    if kind_excluded(u, "priors"):
        return {}
    from toolkit.spec import engine_parameters as PV
    eng = spec.engine()
    card = load_card(eng)
    sp, _ = spec_priors(u, eng, card, declared=PV.declared(spec))
    exc = excluded_parameters(u)
    allp = all_priors(spec, eng, card, sp)
    return {k: allp[k] for k in sorted(allp) if k not in exc}


def plan(spec) -> dict:
    """The draw plan: every uncertainty source and every engine parameter, drawn or fixed, with why."""
    from toolkit.spec.schema import UNCERTAINTY_KINDS
    from toolkit.spec import engine_parameters as PV
    u = spec.raw["uncertainty"]
    eng = spec.engine()
    card = load_card(eng)
    sp, _ = spec_priors(u, eng, card, declared=PV.declared(spec))
    sp = dict(sp, **spec_value_priors(spec, eng))
    svals, sdecl = PV.values(spec), PV.declared(spec)
    dr = drawn(spec)
    exc = excluded_parameters(u)
    inc = [x.get("kind") for x in u.get("sources") or [] if isinstance(x, dict)]
    kex = {x.get("kind"): x.get("reason") for x in u.get("excluded") or [] if isinstance(x, dict) and "kind" in x}
    cal = spec.raw["calibration"]
    moves = ([cal.get("attribute")] if cal.get("method") not in (None, "none") else []) + list(cal.get("parameters") or [])
    sources = []
    from toolkit.spec.schema import CONDITIONAL_KINDS
    for k, what in list(UNCERTAINTY_KINDS.items()) + [("priors", PRIORS_WHAT)] + [
            (c, w) for c, w in CONDITIONAL_KINDS.items() if c in inc or c in kex]:
        if k == "priors":
            declared = set(card["priors"]) | set(sp)
            st = "drawn" if dr else "excluded" if (k in kex or declared) else "none_declared"
            why = kex.get(k) or ("" if dr else "; ".join(f"{n} excluded: {exc[n]}" for n in sorted(exc) if n in declared)
                                 or "; ".join(f"{n} {PV.HELD}" for n in sorted(svals) if n in declared)
                                 or "no prior parameter on the engine card or in the spec")
        else:
            st = "drawn" if k in inc else "excluded"
            why = kex.get(k, "")
        sources.append({"kind": k, "status": st, "what": what, **({"reason": why} if why else {})})
    params, fixed = [], []
    for ps in eng.parameters():
        if ps.name in dr:
            p = dr[ps.name]
            params.append(dict(asdict(p), range=[p.lo, p.hi], status="drawn", source_kind="priors",
                               identifiability="prior_dominated",
                               basis="the calibration does not condition on it (it moves only "
                                     f"{', '.join(map(str, moves)) or 'nothing'}); contraction 0",
                               **({"spec_value": True, "card_value": ps.value} if p.origin == "spec_value" else {})))
            continue
        row = {"name": ps.name, "kind": ps.kind, "value": ps.value, "units": ps.units}
        if ps.name in svals:
            e = sdecl[ps.name]
            why = (f"; its range is excluded: {exc.get(ps.name) or kex.get('priors')}" if e.get("range") is not None
                   else "")
            row.update(status="fixed", value=svals[ps.name], card_value=ps.value, spec_value=True,
                       source=str(e.get("source") or ""),
                       reason=f"{PV.HELD} (engine_parameters: {str(e.get('reason') or '').strip()}){why}")
        elif ps.kind == "fitted":
            on = "engine_parameters" in inc
            row.update(status="drawn" if on else "fixed", source_kind="engine_parameters", range=[ps.lo, ps.hi],
                       dist="uniform", source=ps.source,
                       **({} if on else {"reason": kex.get("engine_parameters") or "engine_parameters not drawn"}))
        elif ps.kind == "calibrated":
            row.update(status="drawn" if "calibration" in inc and ps.name in moves else "fixed",
                       source_kind="calibration", source=ps.source)
        elif ps.name in exc:
            pr_ = card["priors"].get(ps.name) or sp.get(ps.name)
            row.update(status="fixed", reason=f"excluded by the spec: {exc[ps.name]}",
                       prior=asdict(pr_) if pr_ is not None else None)
        elif ps.name in card["priors"] or ps.name in sp:
            row.update(status="fixed", reason=f"priors excluded by the spec: {kex.get('priors')}")
        elif ps.kind == "scenario":
            row.update(status="fixed", reason="scenario value; the spec declares no range (uncertainty.priors)")
        elif ps.name in card["settings"]:
            row.update(status="setting", reason="a numerical setting or structural switch, not an uncertain quantity")
        else:
            row.update(status="fixed", reason=card["fixed"].get(ps.name) or "no prior on the engine card",
                       card_range=[ps.lo, ps.hi] if ps.lo is not None else None, source=ps.source)
        (params if row["status"] == "drawn" else fixed).append(row)
    return {"sources": sources, "drawn": params, "fixed": fixed, "not_exposed": card["not_exposed"],
            "engine_priors_file": card["path"], "engine_priors_sha256": _sha(card["path"]),
            "prior_dominated": sorted(dr), "label_fixed": label_fixed(spec, dr, fixed)}


PRIORS_WHAT = "engine parameters with published ranges (engine-card or spec priors), drawn from their declared priors"


def label_fixed(spec, dr, fixed_rows) -> dict:
    """What the interval label names as held fixed: scenario parameters without a range and parameters excluded by
    name; the other fixed parameters are counted (each is listed with its reason in the draw plan). Parameters held
    at a spec-declared value (engine_parameters) are named apart, as `spec_fixed`."""
    exc = excluded_parameters(spec.raw["uncertainty"])
    held = sorted(r["name"] for r in fixed_rows if r["status"] == "fixed" and r.get("spec_value"))
    named = sorted(r["name"] for r in fixed_rows if r["status"] == "fixed" and r["name"] not in held
                   and (r["kind"] == "scenario" or r["name"] in exc))
    other = sum(1 for r in fixed_rows if r["status"] == "fixed" and r["name"] not in named and r["name"] not in held
                and r["kind"] == "fixed")
    return {"named": named, "other": other, **({"spec_fixed": held} if held else {})}


def _sha(p):
    if not p or not os.path.exists(p):
        return None
    import hashlib
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


# --------------------------------------------------------------------------- toy engine with priors (self-tests)
class ToyPriorEngine(ToyEngine):
    """The toy engine with a DALY weight `dw` (DALYs = dw x burden) and the `synergy` scenario parameter, and a
    priors file given by `priors_path` (self-tests of the priors, the emulator design and the draws)."""

    def __init__(self, results_path: str | None = None, priors_path: str | None = None):
        super().__init__(results_path)
        self.priors_path = priors_path

    def parameters(self) -> list:
        return super().parameters() + [ParamSpec("dw", 0.01, "fixed", "weight", source="toy weight")]

    def run(self, params, unit, package, horizon, seed) -> Outcomes:
        p = resolve_params(self, params)
        o = super().run({k: v for k, v in p.items() if k != "dw"}, unit, package, horizon, seed)
        o.per_capita["dalys"] = {g: p["dw"] * v for g, v in o.per_capita["cases"].items()}
        return o


def toy_priors_file(d: str, dw=(0.005, 0.02), dist="triangular") -> str:
    p = os.path.join(d, "toy_priors.yaml")
    yaml.safe_dump({"priors": {"dw": {"dist": dist, "range": list(dw), "source": "toy citation", "verified": "matched"}},
                    "fixed": {"base": "toy: no range", "k": "toy: no range"}, "settings": ["noise"]}, open(p, "w"))
    return p


def _self_test() -> int:
    import copy
    import tempfile
    import numpy as np
    from toolkit.spec import schema
    fails = []

    def ok(cond, msg):
        print(("PASS " if cond else "FAIL ") + msg)
        if not cond:
            fails.append(msg)

    with tempfile.TemporaryDirectory() as d:
        pp = toy_priors_file(d)
        s0 = schema.load(schema.toy_spec(d))
        r = copy.deepcopy(s0.raw)
        from toolkit import import_guard as _G  # an unregistered toy, registered for this self-test only
        _G.register_test_engine("toolkit.spec.priors:ToyPriorEngine")
        r["engine"] = {"ref": "toolkit.spec.priors:ToyPriorEngine", "config": {"priors_path": pp}}
        s = schema.Spec(r, d)
        ok(schema.validate(s) == [], f"PR1 a spec on an engine with card priors validates unchanged: {schema.validate(s)}")
        dr = drawn(s)
        ok(list(dr) == ["dw"] and dr["dw"].lo == 0.005 and dr["dw"].origin == "engine_card",
           "PR2 an engine-card prior is drawn without the spec listing it (never silently fixed)")
        P = plan(s)
        st = {x["kind"]: x["status"] for x in P["sources"]}
        ok(st == {"engine_parameters": "drawn", "calibration": "drawn", "costs": "excluded", "emulator": "excluded",
                  "priors": "drawn"}, f"PR3 the draw plan lists every source with its status: {st}")
        fx = {x["name"]: x for x in P["fixed"]}
        ok(fx["synergy"]["reason"].startswith("excluded by the spec: toy") and fx["base"]["reason"] == "toy: no range"
           and fx["noise"]["status"] == "setting" and P["label_fixed"] == {"named": ["synergy"], "other": 2},
           f"PR4 fixed parameters are listed with why, scenario ones named for the label: {P['label_fixed']}")
        ok(P["prior_dominated"] == ["dw"] and P["drawn"][-1]["identifiability"] == "prior_dominated",
           "PR5 a prior the calibration does not condition on is classed prior_dominated")

        def bad(mut, needle, label, path=pp):
            rr = copy.deepcopy(r)
            mut(rr)
            errs = schema.validate(schema.Spec(rr, d))
            ok(any(needle in e for e in errs), f"{label}: {errs[:3]}")
        bad(lambda x: x["uncertainty"].update(priors={"synergy": {"dist": "uniform", "range": [0.0, 0.2]}}),
            "source", "PR6 a spec prior without a citation is refused")
        bad(lambda x: x["uncertainty"].update(priors={"eff_a": {"dist": "uniform", "range": [0.3, 0.7], "source": "s"}}),
            "of kind fitted", "PR7 a spec prior on a fitted parameter is refused")
        bad(lambda x: x["uncertainty"].update(priors={"synergy": {"dist": "uniform", "range": [0.1, 0.2], "source": "s"}}),
            "outside the range", "PR8 a range that excludes the point value is refused")
        bad(lambda x: x["uncertainty"].update(priors={"synergy": {"dist": "normal", "range": [-0.1, 0.2], "source": "s"}}),
            "dist", "PR9 an unbounded or unknown distribution is refused (the design box must span every draw)")
        bad(lambda x: x["uncertainty"]["excluded"].append({"parameter": "dw", "reason": ""}), "needs a reason",
            "PR10 a parameter fixed by name without a reason is refused")
        bad(lambda x: x["uncertainty"]["excluded"].append({"parameter": "base", "reason": "r"}), "has no prior",
            "PR11 excluding by name a parameter that has no prior is refused")
        yaml.safe_dump({"priors": {"dw": {"dist": "uniform", "range": [0.005, 0.02], "source": "c"}}}, open(pp, "w"))
        bad(lambda x: None, "no silent defaults", "PR12 a card that leaves a fixed parameter unaccounted for is refused")
        yaml.safe_dump({"priors": {"eff_a": {"dist": "uniform", "range": [0.3, 0.7], "source": "c"}}}, open(pp, "w"))
        bad(lambda x: None, "only a fixed parameter", "PR13 a card prior on a fitted parameter is refused")
        toy_priors_file(d)
        r2 = copy.deepcopy(r)
        r2["uncertainty"]["excluded"] = [x for x in r2["uncertainty"]["excluded"] if x.get("parameter") != "synergy"]
        r2["uncertainty"]["priors"] = {"synergy": {"dist": "uniform", "range": [-0.05, 0.1], "source": "spec citation"}}
        r2["uncertainty"]["excluded"].append({"parameter": "dw", "reason": "owner: fixed for this test"})
        s2 = schema.Spec(r2, d)
        P2 = plan(s2)
        ok(schema.validate(s2) == [] and list(drawn(s2)) == ["synergy"] and P2["label_fixed"]["named"] == ["dw"]
           and drawn(s2)["synergy"].origin == "spec",
           f"PR14 a scenario parameter with a spec range is drawn; one excluded by name is fixed and named: {P2['label_fixed']}")
        # F6 S1-4 (Codex r1): a scenario parameter must be drawn, or excluded by name; a kind-level exclusion of every
        # prior does not satisfy the rule (it would be fixed with no decision test); a card prior may cover it
        for how, mut in (("a spec range", lambda x: x["uncertainty"].update(
                              priors={"synergy": {"dist": "uniform", "range": [-0.05, 0.1], "source": "spec citation"}})),
                         ("a ranged spec value", lambda x: x.update(engine_parameters={"synergy": {
                              "value": 0.05, "range": [0.0, 0.1], "dist": "uniform", "source": "s", "reason": "r",
                              "basis": "owner_judgement"}}))):
            r3 = copy.deepcopy(r)
            r3["uncertainty"]["excluded"] = [x for x in r3["uncertainty"]["excluded"] if x.get("parameter") != "synergy"]
            mut(r3)
            r3["uncertainty"]["excluded"].append({"kind": "priors", "reason": "owner: no priors this run"})
            e3 = schema.validate(schema.Spec(r3, d))
            ok(any("scenario_without_range" in e and "synergy" in e for e in e3),
               f"PR-S14a {how} under a kind-level priors exclusion does not satisfy the scenario rule: {e3[:2]}")
        pp4 = os.path.join(d, "toy_priors_scen.yaml")
        yaml.safe_dump({"priors": {"dw": {"dist": "triangular", "range": [0.005, 0.02], "source": "toy citation"},
                                   "synergy": {"dist": "uniform", "range": [-0.05, 0.1], "source": "card citation"}},
                        "fixed": {"base": "toy: no range", "k": "toy: no range"}, "settings": ["noise"]}, open(pp4, "w"))
        r4 = copy.deepcopy(r)
        r4["engine"]["config"]["priors_path"] = pp4
        r4["uncertainty"]["excluded"] = [x for x in r4["uncertainty"]["excluded"] if x.get("parameter") != "synergy"]
        s4 = schema.Spec(r4, d)
        e4 = schema.validate(s4)
        ok(not e4 and "synergy" in drawn(s4) and drawn(s4)["synergy"].origin == "engine_card",
           f"PR-S14b an engine-card prior on a scenario parameter is accepted and drawn: {e4[:2]}")
        r3 = copy.deepcopy(r)
        r3["uncertainty"]["excluded"].append({"kind": "priors", "reason": "reproduce the spike batch"})
        ok(drawn(schema.Spec(r3, d)) == {} and {x["kind"]: x["status"] for x in plan(schema.Spec(r3, d))["sources"]}["priors"]
           == "excluded", "PR15 excluding the priors kind with a reason holds every prior fixed, and the plan says so")
        rng = np.random.default_rng(1)
        pr = Prior("x", 0.2, 0.1, 0.5, "triangular", "s")
        xs = [pr.sample(rng) for _ in range(4000)]
        lu = Prior("y", 1.0, 0.1, 10.0, "loguniform", "s")
        ys = np.log10([lu.sample(rng) for _ in range(4000)])
        ok(min(xs) >= 0.1 and max(xs) <= 0.5 and abs(np.mean(xs) - (0.1 + 0.2 + 0.5) / 3) < 0.01
           and abs(np.mean(ys)) < 0.05, "PR16 draws stay in the bounded support with the declared shape")
        ok(load_card(ToyEngine())["priors"] == {} and drawn(s0) == {}, "PR17 an engine without a priors file has no priors")
        r4 = copy.deepcopy(r)
        r4["uncertainty"]["excluded"].append({"parameter": "dw", "reason": "owner: held for this test"})
        st4 = {x["kind"]: x for x in plan(schema.Spec(r4, d))["sources"]}["priors"]
        ok(st4["status"] == "excluded" and "dw" in st4.get("reason", "") and "held for this test" in st4["reason"],
           f"PR19 every prior excluded by name: the plan says excluded, with the reasons (Codex r1 P2): {st4}")
        bad(lambda x: x["uncertainty"].update(sources=[{"kind": "priors"}], excluded=[
            {"kind": k, "reason": "r"} for k in ("engine_parameters", "calibration", "costs", "emulator")]
            + [{"parameter": "dw", "reason": "r"}]), "draws nothing",
            "PR21 a spec whose only source is priors, with every prior excluded, is refused (Codex r2 P2)")
        bad(lambda x: x["calibration"].update(method="likelihood", parameters=[], targets={}),
            "does not condition on prior draws",
            "PR20 likelihood calibration with drawn priors is refused: its fit is conditional on their point values "
            "(Codex r1 P1-1)")
        # PR22 (PR 4): calibration-independent intervention prior (e.g. `synergy` on `none` baseline targets) is
        # ALLOWED under likelihood/posterior while baseline-coupled prior (`dw`) is STILL refused.
        t_csv = os.path.join(d, "cal_targets.csv")
        with open(t_csv, "w", encoding="utf-8") as f:
            f.write("unit,start,stop,package,observed,exposure\n")
            f.write("0,0,2,none,120,1000\n")
            f.write("1,0,2,none,240,1000\n")
        r_ci = copy.deepcopy(r)
        r_ci["analysis"]["evaluation"] = "direct"
        r_ci["calibration"] = {
            "method": "likelihood", "attribute": "x", "range": [-2.0, 2.0], "scale": "linear", "parameters": [],
            "targets": {"csv": "cal_targets.csv", "unit": "unit", "start": "start", "stop": "stop",
                        "package": "package", "observed": "observed", "exposure": "exposure", "outcome": "cases"},
        }
        r_ci["uncertainty"]["excluded"] = [x for x in r_ci["uncertainty"]["excluded"] if x.get("parameter") != "synergy"]
        r_ci["uncertainty"]["priors"] = {"synergy": {"dist": "uniform", "range": [-0.05, 0.1], "source": "trial"}}
        r_ci["uncertainty"]["excluded"].append({"parameter": "dw", "reason": "fixed for test"})
        e_ci_ok = [e for e in problems(schema.Spec(r_ci, d)) if "does not condition on prior draws" in e]
        r_ci_dep = copy.deepcopy(r_ci)
        r_ci_dep["calibration"]["targets"]["outcome"] = "dalys"
        r_ci_dep["uncertainty"]["excluded"] = [x for x in r_ci_dep["uncertainty"]["excluded"] if x.get("parameter") != "dw"]
        e_ci_bad = [e for e in problems(schema.Spec(r_ci_dep, d)) if "does not condition on prior draws" in e]
        ok(not e_ci_ok and bool(e_ci_bad) and "dw" in e_ci_bad[0] and "synergy" not in e_ci_bad[0],
           f"PR22 calibration-independent prior (synergy) allowed under likelihood; baseline-coupled prior (dw) refused ({e_ci_ok}, {e_ci_bad})")
        # PR23: static pre-build RequestedEngine check refuses intervention prior active in calibration target package
        # (e.g. reference arm active component) while allowing absent-component intervention priors at SPEC time
        t_mix = os.path.join(d, "cal_targets_mix.csv")
        with open(t_mix, "w", encoding="utf-8") as f:
            f.write("unit,start,stop,package,observed,exposure\n")
            f.write("0,0,2,a,120,1000\n")
            f.write("1,0,2,a,240,1000\n")
        class _FakeReqEng:
            is_placeholder = True
            build_decl = {
                "request": {
                    "components": {
                        "a": {"values": [0, 1], "absent": 0},
                        "b": {"values": [0, 1], "absent": 0},
                    },
                    "decision_inputs": {
                        "a": [{"kind": "parameter", "name": "eff_ref", "why": "reference arm efficacy"}],
                        "b": [{"kind": "parameter", "name": "eff_new", "why": "new arm efficacy"}],
                    },
                }
            }
        r_req = copy.deepcopy(r_ci)
        r_req["calibration"]["targets"]["csv"] = "cal_targets_mix.csv"
        sp_req = schema.Spec(r_req, d)
        dep_req, err_req = _calibration_dependent_priors(
            sp_req, _FakeReqEng(),
            {"eff_ref": Prior("eff_ref", "uniform", 0.3, 0.7, None, "t"),
             "eff_new": Prior("eff_new", "uniform", 0.6, 0.9, None, "t")},
        )
        ok(err_req is None and dep_req == ["eff_ref"],
           f"PR23 RequestedEngine static coupling flags active-package prior eff_ref and allows absent eff_new ({dep_req}, {err_req})")
        # PR25 (PR 20.1): RequestedEngine static coupling reads multi-outcome PR20 panel CSVs via panel_targets
        # (with outcome_column instead of top-level outcome) and coupling refusal warns NOT to switch posterior->likelihood.
        t_mo = os.path.join(d, "cal_targets_mo.csv")
        with open(t_mo, "w", encoding="utf-8") as f:
            f.write("unit,start,stop,package,outcome,observed,exposure\n")
            f.write("0,0,2,a,cases,120,1000\n")
            f.write("1,0,2,a,dalys,240,1000\n")
        r_req_mo = copy.deepcopy(r_req)
        r_req_mo["calibration"]["targets"].pop("outcome", None)
        r_req_mo["calibration"]["targets"]["outcome_column"] = "outcome"
        r_req_mo["calibration"]["targets"]["csv"] = "cal_targets_mo.csv"
        dep_mo, err_mo = _calibration_dependent_priors(
            schema.Spec(r_req_mo, d), _FakeReqEng(),
            {"eff_ref": Prior("eff_ref", "uniform", 0.3, 0.7, None, "t"),
             "eff_new": Prior("eff_new", "uniform", 0.6, 0.9, None, "t")},
        )
        ok(err_mo is None and dep_mo == ["eff_ref"]
           and any("Do NOT switch calibration.method from posterior to likelihood" in e for e in e_ci_bad),
           f"PR25 RequestedEngine static check handles multi-outcome panel CSVs and refusal warns against posterior->likelihood ({dep_mo}, {err_mo})")
        # PR24 (PR 17 #7): _calibration_dependent_priors accepts an already-instantiated `eng` on an unsigned
        # `engine: {build: ...}` spec (before engine_choice.json exists) via schema.with_engine(spec, eng).
        r_bld = copy.deepcopy(r_ci_dep)
        r_bld["engine"] = {"build": {"id": "toy_built_pr24", "kind": "closed_form", "rationale": "test"}}
        sp_bld = schema.Spec(r_bld, d)
        eng_bld = ToyPriorEngine(priors_path=pp)
        dep_bld, err_bld = _calibration_dependent_priors(sp_bld, eng_bld, {"dw": drawn(s)["dw"]})
        ok(err_bld is None and dep_bld == ["dw"],
           f"PR24 unsigned built-engine spec detects baseline-coupled prior via schema.with_engine ({dep_bld}, {err_bld})")
        # the malaria card's priors file: every fixed parameter accounted for, ranges contain the point values
        try:
            from toolkit.engines.malaria.engine import MalariaEngine
            mc = load_card(MalariaEngine())
            ok(mc["path"] and mc["problems"] == [] and {"smc_cov", "use_rate", "net_retention_half", "dw_moderate",
                                                        "dw_severe", "cfr_severe_treated"} <= set(mc["priors"]),
               f"PR18 the malaria priors file is complete and consistent with the engine: {mc['problems'][:3]}")
        except ImportError as e:
            ok(False, f"PR18 the malaria engine imports: {e}")
    # DI9 (docs/design/v2-derived-inputs.md §3.4): priors target engine parameters only.
    with tempfile.TemporaryDirectory() as d:
        s0 = schema.load(schema.toy_spec(d))

        def errs_of(mut):
            r = copy.deepcopy(s0.raw)
            r["decision_units"]["engine_attributes"] = {"group": {"column": "grp"}}
            mut(r)
            return schema.validate(schema.Spec(r, d))
        rng = {"dist": "uniform", "range": [0.0, 1.0], "source": "a survey"}
        e = errs_of(lambda r: r["uncertainty"].update(priors={"group": rng}))
        ok(any(x.startswith("prior_target_not_parameter") and "group" in x for x in e),
           f"DI9a a prior in uncertainty.priors on a data-bound unit attribute gives prior_target_not_parameter: {e[:2]}")
        e = errs_of(lambda r: r["uncertainty"].update(priors={"synergy": {"dist": "uniform", "range": [-0.5, 0.5],
                                                                          "source": "a trial"}}))
        ok(not any(x.startswith("prior_target_not_parameter") for x in e),
           f"DI9b a prior on an engine (scenario) parameter passes: {e[:2]}")
        post = {"method": "posterior", "attribute": "x", "range": [-2, 2], "parameters": [], "scale": "linear",
                "targets": {"csv": "units.csv", "unit": "id", "start": "id", "package": "id", "observed": "tgt",
                            "exposure": "pop", "period": 1},
                "priors": {"x": {"dist": "uniform", "range": [-2, 2], "source": "a latent intensity, wide"},
                           "group": rng},
                "observation": {"model": "poisson"}}
        e = errs_of(lambda r: (r.update(calibration=post), r["analysis"].update(evaluation="direct")))
        ok(any(x.startswith("prior_target_not_parameter") and "group" in x for x in e)
           and not any(x.startswith("prior_target_not_parameter") and " x " in f" {x} " for x in e),
           f"DI9c a calibration.priors entry on a data-bound attribute is refused; the posterior's latent quantity "
           f"with a declared observation model passes: {[x for x in e if 'prior_target' in x][:3]}")
    if fails:
        print(f"FAILED: {len(fails)} case(s)")
        return 1
    print("OK: all self-test cases passed.")
    return 0


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["--self-test"]:
        return _self_test()
    if argv[:1] == ["--plan"] and len(argv) == 2:
        from toolkit.spec import schema
        s = schema.load(argv[1])
        print(yaml.safe_dump({"problems": schema.validate(s), "label": s.uncertainty_scope()["label"],
                              "plan": plan(s)}, sort_keys=False, width=120))
        return 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main())
