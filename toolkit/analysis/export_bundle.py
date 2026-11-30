#!/usr/bin/env python3
"""Self-contained scientific model bundle exporter (PR 5).

    python3 toolkit/analysis/export_bundle.py <run_dir> [--verify]
    python3 toolkit/analysis/export_bundle.py --self-test

Exports a compact, readable, zero-external-dependency `<run_dir>/model_bundle/` from a completed
`toolkit/analysis/run.py` directory so external reviewers, decision-makers, and blinded evaluators
can inspect the exact mechanistic equations, economic/discounting math, frozen calibrated state,
and reproduce deterministic outputs completely offline with `PYTHONPATH=""` (no dependency on the
orchestration harness):

    model_bundle/
      engine/
        contract.py          # read-only standalone copy of Engine/EngineCard/Outcomes dataclasses
        engine.py (+ card)   # verified built-engine snapshot or registered engine module
      inputs/
        decision_spec.yaml   # frozen spec + cited CSV input tables
      parameters/
        frozen_state.json    # calibrated theta0, z0, strategies, expected deterministic totals
      model_math.py          # readable standalone engine runner, discounting, costing & CEA math
      reproduce.py           # offline CLI (`--verify`, `--json`)
      manifest.json          # SHA-256 digests of every exported file + source analysis manifest

Fail-closed guarantees:
- Requires `analysis/manifest.json` with `status == "complete"`.
- For agent-built engines, verifies the admitted snapshot via `toolkit.engines.built.snapshot.verify_admitted_engine()`.
- All writes under `run_dir/model_bundle/` go through `scripts/lib/safe_io.py:write_nofollow` (0 `write_audit` sites).
- Never names any disease, country, or intervention (`added_domain_terms == []`).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import inspect
import json
import os
import subprocess
import sys
from typing import Any, Mapping

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

PRODUCER = "toolkit/analysis/export_bundle.py"
BUNDLE_DIR_REL = "model_bundle"


def _sio():
    from toolkit.analysis.artifacts import _safe_io
    return _safe_io()


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _read_yaml_rel(run_dir: str, rel: str) -> dict | None:
    try:
        raw, _ = _sio().read_nofollow(run_dir, rel.replace(os.sep, "/"))
    except (FileNotFoundError, OSError):
        return None
    doc = yaml.safe_load(raw.decode("utf-8"))
    return doc if isinstance(doc, dict) else None


def _read_json_rel(run_dir: str, rel: str) -> dict | None:
    try:
        raw, _ = _sio().read_nofollow(run_dir, rel.replace(os.sep, "/"))
    except (FileNotFoundError, OSError):
        return None
    doc = json.loads(raw.decode("utf-8"))
    return doc if isinstance(doc, dict) else None


def _collect_input_csvs(spec_raw: Mapping) -> list[str]:
    rels: list[str] = []

    def _add(val: Any) -> None:
        if isinstance(val, str) and val.strip() and not os.path.isabs(val):
            norm = os.path.normpath(val).replace(os.sep, "/")
            if not norm.startswith("..") and norm not in rels:
                rels.append(norm)

    du = spec_raw.get("decision_units") or {}
    _add(du.get("csv"))
    cal = spec_raw.get("calibration") or {}
    t = cal.get("targets") if isinstance(cal.get("targets"), dict) else {}
    _add(t.get("csv"))
    _add(t.get("holdout_csv"))
    val = spec_raw.get("validation") or {}
    bur = val.get("burden") if isinstance(val.get("burden"), dict) else {}
    _add(bur.get("csv"))
    ce = spec_raw.get("cost_effectiveness") or {}
    hm = ce.get("health_measure") if isinstance(ce.get("health_measure"), dict) else {}
    lt = hm.get("life_table")
    if isinstance(lt, dict):
        _add(lt.get("csv"))
    elif isinstance(lt, str):
        _add(lt)
    return rels


def _resolve_engine_files(run_dir: str, spec, eng_art: Mapping | None) -> tuple[dict[str, bytes], dict[str, Any]]:
    """Return `(files_map, engine_meta)` where `files_map` maps filenames under `model_bundle/engine/` to raw bytes."""
    spec_raw = spec.raw
    adm_path = os.path.join(run_dir, "engine_build", "admission.json")
    if os.path.isfile(adm_path):
        from toolkit.engines.built import snapshot as BSNAP
        req_sign = os.path.isfile(os.path.join(run_dir, "engine_build", "signoff.json"))
        info, probs = BSNAP.verify_admitted_engine(run_dir, require_signoff=req_sign)
        if probs:
            raise ValueError(f"export_bundle: admitted built engine failed verification: {'; '.join(probs[:3])}")
        vfiles = dict(info.get("verified_files") or {})
        adm = info.get("adm") or {}
        b_decl = (spec_raw.get("engine") or {}).get("build") or {}
        b_req = (b_decl.get("request") or {}) if isinstance(b_decl, Mapping) else {}
        cfg_map = b_req.get("configs") if isinstance(b_req, Mapping) else {}
        default_cfg = dict((cfg_map or {}).get("default") or {}) if isinstance(cfg_map, Mapping) else {}
        eng_cfg = dict((spec_raw.get("engine") or {}).get("config") or {})
        if default_cfg and not eng_cfg:
            eng_cfg = default_cfg
        build_kind = str(adm.get("kind") or (b_decl.get("kind") if isinstance(b_decl, Mapping) else None) or "closed_form")
        meta = {
            "kind": "built",
            "build_kind": build_kind,
            "module": "engine",
            "class_name": str(adm.get("class_name") or (spec_raw.get("engine") or {}).get("class") or "Model"),
            "snapshot_sha256": info.get("snapshot_sha256"),
            "config": eng_cfg,
        }
        return vfiles, meta

    eng_block = spec_raw.get("engine") or {}
    ref = str(eng_block.get("ref") or (eng_art or {}).get("ref") or "")
    cls = type(spec.engine())
    cls_name = cls.__name__
    src_file = os.path.abspath(inspect.getfile(cls))
    src_dir = os.path.dirname(src_file)
    files: dict[str, bytes] = {}
    base_py = os.path.basename(src_file)
    with open(src_file, "rb") as f:
        src_bytes = f.read()
    files[base_py] = src_bytes
    # Include toolkit/engines/hooks.py when a shipped engine (e.g. renewal) imports it
    if b"toolkit.engines.hooks" in src_bytes or b"hooks" in src_bytes:
        hooks_src = os.path.join(ROOT, "toolkit", "engines", "hooks.py")
        if os.path.isfile(hooks_src):
            with open(hooks_src, "rb") as f:
                files["hooks.py"] = f.read()
    # Include sibling YAML card/priors if present in the same engine folder
    for sib in ("card.yaml", "priors.yaml", "decision_inputs.yaml"):
        sp = os.path.join(src_dir, sib)
        if os.path.isfile(sp):
            with open(sp, "rb") as f:
                files[sib] = f.read()
    meta = {
        "kind": "registered",
        "module": os.path.splitext(base_py)[0],
        "class_name": cls_name,
        "ref": ref,
        "config": dict(eng_block.get("config") or {}),
    }
    return files, meta


def _model_math_source(engine_module: str) -> str:
    """Clean, self-contained, human-readable mathematical engine & CEA evaluator with ZERO harness imports."""
    if not engine_module.isidentifier():
        raise ValueError(f"export_bundle: invalid engine module identifier {engine_module!r}")
    return ('''#!/usr/bin/env python3
"""Standalone scientific model & cost-effectiveness evaluation module.

Self-contained reproduction module exported from a completed run. Runs completely offline with
`PYTHONPATH=""` and zero external orchestration dependencies:
1. Loads the verified mechanistic engine from `./engine/`.
2. Re-evaluates every decision unit x strategy pair at the frozen calibrated state (`theta0`, `z0`).
3. Computes exact age-group-weighted outcomes, discounted health losses (Murray 1994 continuous
   YLL and uniform-accrual YLD/QALY weights), price-indexed programme & consequence costs across
   declared perspectives (`health_system`, `societal`), dominance frontier, and NMB choices.
4. Verifies manifest SHA-256 integrity and numerical parity against `parameters/frozen_state.json`.
"""
from __future__ import annotations

import csv
import hashlib
import inspect
import json
import math
import os
import sys
import types
from typing import Any, Mapping


# --------------------------------------------------------------------------- Contract shim & engine loader
def _install_contract_shim(engine_dir: str) -> Any:
    """Register `./engine/contract.py` (and optional `./engine/hooks.py`) under `toolkit.engines.*`
    so the exported engine imports completely standalone."""
    if engine_dir not in sys.path:
        sys.path.insert(0, engine_dir)
    import contract as local_contract  # noqa: PLC0415

    tk_mod = sys.modules.setdefault("toolkit", types.ModuleType("toolkit"))
    eng_pkg = sys.modules.setdefault("toolkit.engines", types.ModuleType("toolkit.engines"))
    tk_mod.engines = eng_pkg
    eng_pkg.contract = local_contract
    sys.modules["toolkit.engines.contract"] = local_contract
    if os.path.isfile(os.path.join(engine_dir, "hooks.py")):
        import hooks as local_hooks  # noqa: PLC0415
        eng_pkg.hooks = local_hooks
        sys.modules["toolkit.engines.hooks"] = local_hooks
    return local_contract


_AGE_POP_ATTR_PRIORITY = (
    "age_population", "age_populations", "age_pop", "population_by_age", "pop_by_age",
    "age_shares", "age_weights", "age_distribution",
    "group_shares", "stratum_shares", "strata_shares", "risk_shares",
    "pop_shares", "population_shares", "group_populations", "stratum_populations",
)
_AGE_POP_INCLUDE = ("pop", "share", "weight", "dist")
_AGE_POP_EXCLUDE = ("contact", "rate", "mort", "hazard", "eff")


def _normalize_age_vec(age_groups: list[str], vec: Any) -> dict[str, float] | None:
    if isinstance(vec, Mapping):
        if not age_groups or not all(str(g) in vec for g in age_groups):
            return None
        try:
            fv = [float(vec[str(g)]) for g in age_groups]
        except (TypeError, ValueError):
            return None
    elif isinstance(vec, (list, tuple)) and len(vec) == len(age_groups):
        try:
            fv = [float(x) for x in vec]
        except (TypeError, ValueError):
            return None
    else:
        return None
    tot = sum(fv)
    if tot > 0.0 and all(math.isfinite(x) and x >= 0.0 for x in fv):
        return {str(g): x / tot for g, x in zip(age_groups, fv)}
    return None


def _compute_built_age_shares(age_groups: list[str], unit_attrs: Any) -> tuple[dict[str, float], bool]:
    """Harness-computed `meta.age_shares` matching `toolkit/engines/built/worker.py` (BE14)."""
    groups = [str(g) for g in (age_groups or ())]
    if not groups:
        return {"all": 1.0}, True
    attrs = unit_attrs if isinstance(unit_attrs, Mapping) else {}
    lower_map = {str(k).lower(): attrs[k] for k in sorted(attrs, key=str)}
    for pname in _AGE_POP_ATTR_PRIORITY:
        if pname in lower_map:
            norm = _normalize_age_vec(groups, lower_map[pname])
            if norm is not None:
                return norm, True
    for k in sorted(lower_map):
        if ("age" in k and any(tok in k for tok in _AGE_POP_INCLUDE)
                and not any(tok in k for tok in _AGE_POP_EXCLUDE)):
            norm = _normalize_age_vec(groups, lower_map[k])
            if norm is not None:
                return norm, True
    u_sh = 1.0 / len(groups)
    return {g: u_sh for g in groups}, False


class _BuiltModelAdapter:
    """Thin standalone wrapper adapting an agent-built `Model` (`evaluate` or `build_sim`+`read_outcomes`)
    to the standard `Engine.run(params, unit, package, horizon, seed)` contract with BE14 `age_shares` parity."""

    def __init__(self, model: Any, build_kind: str, contract: Any):
        self._model = model
        self._build_kind = build_kind
        self._contract = contract
        self._card = model.describe()

    def describe(self):
        return self._card

    def parameters(self):
        return self._model.parameters()

    def run(self, params: Mapping[str, Any], unit: Any, package: Any, horizon: Any, seed: int = 1):
        resolved = self._contract.resolve_params(self._model, params)
        groups = [str(g) for g in (self._card.age_groups or ())]
        # Compute authoritative BE14 age_shares BEFORE invoking model code so mutation cannot poison them
        auth_age_shares, from_harness = _compute_built_age_shares(
            groups, getattr(unit, "attributes", None),
        )
        if self._build_kind == "starsim_module" or (
            hasattr(self._model, "build_sim") and hasattr(self._model, "read_outcomes")
            and not hasattr(self._model, "evaluate")
        ):
            sim = self._model.build_sim(resolved, unit, package, horizon)
            sim.pars.rand_seed = int(seed)
            sim.run()
            out = self._model.read_outcomes(sim, unit, package, horizon)
        else:
            out = self._model.evaluate(resolved, unit, package, horizon)
        meta = dict(out.meta or {})
        model_sh = meta.pop("age_shares", None)
        if from_harness:
            meta["age_shares"] = auth_age_shares
        else:
            norm_m = _normalize_age_vec(groups, model_sh)
            meta["age_shares"] = norm_m if norm_m is not None else auth_age_shares
        return self._contract.Outcomes(out.per_capita, out.windows, out.cost_drivers, meta)


def load_engine(bundle_dir: str, state: Mapping[str, Any]):
    """Instantiate the frozen mechanistic engine directly from `./engine/`."""
    engine_dir = os.path.join(os.path.abspath(bundle_dir), "engine")
    contract = _install_contract_shim(engine_dir)
    eng_info = state["engine"]
    cls_name = str(eng_info.get("class_name") or "")
    import __ENGINE_MOD__ as mod  # noqa: PLC0415
    cls = getattr(mod, cls_name, None) if cls_name else None
    if cls is None:
        # Auto-discover standard Engine (`run`) or agent-built Model (`evaluate` / `build_sim`)
        for _nm, obj in vars(mod).items():
            if not isinstance(obj, type) or obj is contract.Engine:
                continue
            if all(hasattr(obj, m) for m in ("describe", "parameters", "run")):
                cls = obj
                break
            if all(hasattr(obj, m) for m in ("describe", "parameters", "evaluate")):
                cls = obj
                break
            if all(hasattr(obj, m) for m in ("describe", "parameters", "build_sim", "read_outcomes")):
                cls = obj
                break
    if cls is None:
        raise RuntimeError("Could not locate Engine/Model class in ./engine/__ENGINE_MOD__.py")
    cfg = dict(eng_info.get("config") or {})
    sig = inspect.signature(cls.__init__)
    params = [p for p in sig.parameters.values() if p.name != "self"]
    if not params:
        inst = cls()
    elif any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params):
        inst = cls(**cfg)
    else:
        kw = {k: v for k, v in cfg.items() if k in sig.parameters}
        inst = cls(**kw)
    if str(eng_info.get("kind") or "") == "built" or not callable(getattr(inst, "run", None)):
        return _BuiltModelAdapter(inst, str(eng_info.get("build_kind") or "closed_form"), contract)
    return inst'''.replace("__ENGINE_MOD__", engine_module)) + '''


# --------------------------------------------------------------------------- Discounting & YLL (Murray 1994)
def discount_uniform(t0: float, t1: float, rate: float, base_year: float) -> float:
    """Continuous uniform-accrual present-value factor over `[t0, t1]` discounted to `base_year`."""
    r = float(rate)
    if r == 0.0:
        return 1.0
    dt = max(float(t1) - float(t0), 1e-12)
    a0, a1 = float(t0) - float(base_year), float(t1) - float(base_year)
    lam = math.log(1.0 + r)
    return (math.exp(-lam * a0) - math.exp(-lam * a1)) / (lam * dt)


def discount_start_of_year(t0: float, t1: float, rate: float, base_year: float) -> float:
    """Sum of start-of-year discount factors across years in `[t0, t1)` (matches `cea.py` CE12)."""
    s0, s1, r, b = float(t0), float(t1), float(rate), float(base_year)
    n_full = int(math.floor(s1 - s0 + 1e-9))
    rem = (s1 - s0) - n_full
    tot = sum((1.0 + r) ** (-(s0 + j - b)) for j in range(n_full))
    if rem > 1e-9:
        tot += rem * ((1.0 + r) ** (-(s0 + n_full - b)))
    return float(tot)


def yll_discounted(remaining_life_years: float, rate: float) -> float:
    """Murray (1994) continuous discounted years of life lost: `(1 - exp(-r*L))/r` (matches `cea.py` CE11)."""
    L = max(float(remaining_life_years), 0.0)
    r = float(rate)
    if r <= 0.0:
        return L
    return (1.0 - math.exp(-r * L)) / r


def interpolate_life_table(rows: list[tuple[float, float]], age: float) -> float:
    """Linear interpolation of remaining life expectancy `e(x)` at `age`."""
    if not rows:
        return 0.0
    a = float(age)
    if a <= rows[0][0]:
        return rows[0][1]
    if a >= rows[-1][0]:
        return rows[-1][1]
    for (x0, y0), (x1, y1) in zip(rows, rows[1:]):
        if x0 <= a <= x1:
            frac = (a - x0) / max(x1 - x0, 1e-12)
            return y0 + frac * (y1 - y0)
    return rows[-1][1]


# --------------------------------------------------------------------------- Price indexing & costing
def price_factor(item: Mapping[str, Any], prices: Mapping[str, Any]) -> float:
    """Convert an item's unit price from `price_year` to `prices.base_year`."""
    rule = str(item.get("price_rule") or "as_published")
    if rule == "as_published":
        return 1.0
    by = str(prices["base_year"])
    py = str(item["price_year"])
    if rule == "index":
        idx = {str(k): float(v) for k, v in (prices.get("index") or {}).items()}
        return idx[by] / idx[py]
    if rule == "local_index":
        loc = prices["local"]
        ex = {str(k): float(v) for k, v in (loc.get("exchange_rate") or {}).items()}
        ix = {str(k): float(v) for k, v in (loc.get("index") or {}).items()}
        return (ex[py] * (ix[by] / ix[py])) / ex[by]
    return 1.0


def item_cost(
    it: Mapping[str, Any],
    unit_row: Mapping[str, Any],
    options: Mapping[str, Any],
    *,
    pkg_name: str,
    pkg_components: Mapping[str, list[str]],
    cost_drivers_by_pkg: Mapping[str, Mapping[str, float]],
    floor: bool = False,
) -> float:
    """Exact programme cost of one declared cost item for `(unit, package)` in base-year currency."""
    comps = options.get("components") or {}
    pops = options.get("populations") or {}
    cd = comps.get(it["component"]) or {}
    basis = str(it["basis"])
    if basis == "per_outcome":
        oc_name = str(it["outcome"])
        v = float(cost_drivers_by_pkg[pkg_name][oc_name])
        if it.get("incremental"):
            without = set(pkg_components[pkg_name]) - {str(it["component"])}
            base = next((n for n, cs in pkg_components.items() if set(cs) == without), None)
            if base is None:
                raise ValueError(f"cost item {it['id']}: missing base package without {it['component']}")
            b = float(cost_drivers_by_pkg[base][oc_name])
            v = max(v - b, 0.0) if floor else (v - b)
        q = v
    elif basis in ("per_unit", "fixed"):
        q = 1.0
    else:
        pop_key = cd["eligible"] if basis in ("per_eligible", "per_reached") else it.get("population", "total")
        q = float(unit_row[pops[pop_key]])
        if basis == "per_reached":
            q *= float(cd["reach_share"])
        if basis == "per_commodity":
            q /= float(it["people_per_commodity"])
    return (
        float(it["value"])
        * price_factor(it, options.get("prices") or {})
        * q
        * float(it.get("share", 1.0))
        * float(it.get("times", 1.0))
        * float(it.get("years", 1.0))
    )


# --------------------------------------------------------------------------- Deterministic evaluation
def _calibrated_value(z: float | None, scale: str | None) -> float | None:
    if z is None:
        return None
    return math.exp(float(z)) if scale == "log" else float(z)


def _unit_attributes(row: Mapping[str, Any], attr_map: Mapping[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, m in (attr_map or {}).items():
        if isinstance(m, Mapping):
            if "value" in m:
                out[k] = m["value"]
            elif "column" in m:
                raw = row[m["column"]]
                if "split" not in m:
                    try:
                        out[k] = float(raw)
                    except (TypeError, ValueError):
                        out[k] = raw
                elif "empty" in m and str(raw).strip() == str(m["empty"]).strip():
                    out[k] = []
                else:
                    out[k] = [float(x) for x in str(raw).split(m["split"])]
            elif "columns" in m:
                cols = m["columns"]
                if isinstance(cols, Mapping):
                    out[k] = {g: float(row[c]) for g, c in cols.items()}
                else:
                    out[k] = [float(row[c]) for c in cols]
        else:
            out[k] = m
    return out


def _group_sizes(res_meta: Mapping[str, Any], pops: Mapping[str, Any], row: Mapping[str, Any]) -> dict[str, float]:
    sh = (res_meta or {}).get("age_shares") or {}
    out: dict[str, float] = {}
    for pm in pops.values():
        gs = pm["age_groups"]
        w = sum(float(sh.get(g, 1.0 / max(len(gs), 1))) for g in gs)
        for g in gs:
            sg = float(sh.get(g, 1.0 / max(len(gs), 1)))
            out[g] = out.get(g, 0.0) + (sg / w * float(row[pm["column"]]) if w > 0 else 0.0)
    return out


def evaluate_point(bundle_dir: str, state: Mapping[str, Any]) -> dict[str, Any]:
    """Run the frozen engine across all `(unit, strategy)` pairs at `(theta0, z0)`."""
    engine_dir = os.path.join(os.path.abspath(bundle_dir), "engine")
    contract = _install_contract_shim(engine_dir)
    eng = load_engine(bundle_dir, state)

    units_csv = os.path.join(bundle_dir, "inputs", state["units_csv_rel"])
    with open(units_csv, newline="", encoding="utf-8") as f:
        unit_rows = list(csv.DictReader(f))
    uid_col = state["uid_col"]
    theta0 = {str(k): float(v) for k, v in (state.get("theta0") or {}).items()}
    z0 = state.get("z0") or {}
    cal_attr = state.get("calibration_attribute")
    cal_scale = state.get("calibration_scale") or "linear"
    hz_cfg = state["horizon"]
    hz = contract.Horizon(
        float(hz_cfg["start"]),
        float(hz_cfg["stop"]),
        (float(hz_cfg["window"][0]), float(hz_cfg["window"][1])),
        {str(k): list(v) for k, v in (hz_cfg.get("windows") or {}).items()},
    )
    direct_seed = int(state.get("direct_seed", 1))
    pops = state["populations"]
    attr_map = state.get("engine_attributes") or {}
    cost_outputs = state.get("cost_outputs") or {}
    outcomes = list(state.get("outcomes") or [])
    packages = state["packages"]

    out_by_unit: dict[str, dict[str, Any]] = {}
    for row in unit_rows:
        uid = str(row[uid_col])
        attrs = _unit_attributes(row, attr_map)
        if cal_attr and uid in z0 and z0[uid] is not None:
            attrs[cal_attr] = _calibrated_value(z0[uid], cal_scale)
        uspec = contract.UnitSpec(uid, attrs)
        y_u: dict[str, dict[str, float]] = {}
        yg_u: dict[str, dict[str, dict[str, float]]] = {}
        cost_u: dict[str, dict[str, float]] = {}
        for pname, pdict in packages.items():
            res = eng.run(theta0, uspec, contract.Package(pname, dict(pdict)), hz, direct_seed)
            gs = _group_sizes(res.meta, pops, row)
            tot_pop = sum(gs.values())
            y_u[pname] = {}
            yg_u[pname] = {}
            for oc in outcomes:
                if oc in res.per_capita:
                    by_g = {str(g): float(res.per_capita[oc][g]) * float(gs.get(g, 0.0)) for g in res.per_capita[oc]}
                    yg_u[pname][oc] = by_g
                    y_u[pname][oc] = sum(by_g.values())
            cost_u[pname] = {}
            for cname, drv_raw in cost_outputs.items():
                drv = str(drv_raw["cost_driver"]) if isinstance(drv_raw, Mapping) and "cost_driver" in drv_raw else str(drv_raw)
                if drv in res.cost_drivers:
                    cost_u[pname][cname] = float(res.cost_drivers[drv]) * tot_pop
        # Apply frozen burden-anchor scaling factors (matching toolkit/analysis/burden.py:apply_anchor)
        ba = state.get("burden_anchor")
        if isinstance(ba, Mapping):
            fu = (ba.get("unit_factors") or {}).get(uid) or {}
            cscale = ba.get("cost_scaling") or {}
            if fu:
                for pname in list(y_u):
                    for oc, fac in fu.items():
                        f_val = float(fac)
                        if oc in y_u[pname]:
                            y_u[pname][oc] = float(y_u[pname][oc]) * f_val
                        if oc in yg_u[pname]:
                            yg_u[pname][oc] = {g: float(v) * f_val for g, v in yg_u[pname][oc].items()}
                    for cname, oc_key in cscale.items():
                        if oc_key in fu and cname in cost_u[pname]:
                            cost_u[pname][cname] = float(cost_u[pname][cname]) * float(fu[oc_key])
        out_by_unit[uid] = {"y": y_u, "y_group": yg_u, "cost": cost_u, "row": row}
    return out_by_unit


def evaluate_cea(bundle_dir: str, state: Mapping[str, Any], out_by_unit: Mapping[str, Any]) -> dict[str, Any]:
    """Compose discounted multi-perspective CEA totals `(cost, health_rel_to_ref)` from engine outputs."""
    ce = state.get("cost_effectiveness")
    if not isinstance(ce, Mapping):
        return {}
    strategies = list(ce["strategies"])
    ref = str(ce["reference"])
    perspectives = list(ce["perspectives"])
    th = ce["time_horizon"]
    disc = ce["discounting"]
    t0, t1 = float(th["start"]), float(th["stop"])
    byr = float(disc["base_year"])
    r_c = float(disc["costs"]["rate"])
    r_h = float(disc["health"]["rate"])
    df_c = discount_uniform(t0, t1, r_c, byr)
    df_h = discount_uniform(t0, t1, r_h, byr)
    df_start = (1.0 + r_c) ** (-(t0 - byr)) if r_c > 0.0 else 1.0
    df_annual = discount_start_of_year(t0, t1, r_c, byr) / max(t1 - t0, 1e-12)

    life_table: list[tuple[float, float]] = []
    lt_rel = state.get("life_table_rel")
    if isinstance(lt_rel, str) and lt_rel:
        lt_path = os.path.join(bundle_dir, "inputs", lt_rel)
        if os.path.isfile(lt_path):
            lt_cfg = (ce.get("health_measure") or {}).get("life_table")
            lt_age_col = lt_cfg.get("age") if isinstance(lt_cfg, Mapping) else None
            lt_rem_col = lt_cfg.get("remaining") if isinstance(lt_cfg, Mapping) else None
            with open(lt_path, newline="", encoding="utf-8") as f:
                rdr = csv.DictReader(f)
                cols = list(rdr.fieldnames or [])
                acol = lt_age_col if (lt_age_col in cols) else next((c for c in cols if "age" in c.lower()), cols[0])
                ecol = lt_rem_col if (lt_rem_col in cols) else next((c for c in cols if c != acol), cols[1])
                for r in rdr:
                    life_table.append((float(r[acol]), float(r[ecol])))
            life_table.sort(key=lambda x: x[0])

    options = state["options"]
    pkg_comps = state["package_components"]
    item_meta = {str(it["id"]): it for it in (options.get("cost_items") or [])}
    payers_map = {str(k): str(v) for k, v in (ce.get("payers") or {}).items()}
    cc_list = list(ce.get("consequence_costs") or [])
    hm = ce["health_measure"]
    hkind = str(hm["kind"])
    prices_cfg = options.get("prices") or {}

    # Aggregate events and programme costs across all units
    evs_by_s: dict[str, dict[str, dict[str, float]]] = {s: {} for s in strategies}
    prog_by_s: dict[str, dict[str, float]] = {s: {} for s in strategies}
    for uid, udat in out_by_unit.items():
        urow = udat["row"]
        for s in strategies:
            for oc, by_g in (udat["y_group"].get(s) or {}).items():
                slot = evs_by_s[s].setdefault(oc, {})
                for g, val in by_g.items():
                    slot[g] = slot.get(g, 0.0) + float(val)
            cs = set(pkg_comps.get(s) or ())
            for it in (options.get("cost_items") or []):
                if str(it["component"]) in cs:
                    cval = item_cost(
                        it, urow, options,
                        pkg_name=s, pkg_components=pkg_comps, cost_drivers_by_pkg=udat["cost"], floor=False,
                    )
                    iid = str(it["id"])
                    prog_by_s[s][iid] = prog_by_s[s].get(iid, 0.0) + float(cval)

    costs_by_payer: dict[str, dict[str, float]] = {}
    health_loss: dict[str, float] = {}
    for s in strategies:
        p_tot = {"health_system": 0.0, "household": 0.0, "other": 0.0}
        for iid, raw_c in prog_by_s[s].items():
            it = item_meta[iid]
            py = payers_map.get(iid, "health_system")
            if it.get("years") is not None:
                dc = float(raw_c) * df_annual
            elif it.get("basis") == "per_outcome":
                dc = float(raw_c) * df_c
            else:
                dc = float(raw_c) * df_start
            p_tot[py] = p_tot.get(py, 0.0) + dc
        for cc in cc_list:
            oc = str(cc["outcome"])
            n_ev = sum(float(v) for v in (evs_by_s[s].get(oc) or {}).values())
            u_val = float(cc["value"]) * price_factor(cc, prices_cfg)
            py = str(cc["payer"])
            p_tot[py] = p_tot.get(py, 0.0) + n_ev * u_val * df_c
        costs_by_payer[s] = p_tot

        hl = 0.0
        aae = hm.get("age_at_event") or {}
        for oc, cfg in (hm.get("events") or {}).items():
            by_g = evs_by_s[s].get(oc) or {}
            if cfg.get("death") is True:
                for g, cnt in by_g.items():
                    if th.get("deaths") == "lifetime":
                        rem_L = interpolate_life_table(life_table, float(aae[g]))
                        hl += float(cnt) * yll_discounted(rem_L, r_h) * df_h
                    else:
                        hl += float(cnt) * 0.5 * (t1 - t0) * df_h
            else:
                wkey = "yld" if hkind == "dalys" else "qaly"
                w_field = "weight" if hkind == "dalys" else "decrement"
                w_sub = cfg[wkey]
                hl += sum(float(v) for v in by_g.values()) * float(w_sub[w_field]) * float(w_sub["duration_years"]) * df_h
        health_loss[s] = hl

    ref_hl = health_loss[ref]
    health_rel = {s: ref_hl - health_loss[s] for s in strategies}
    persp_res: dict[str, dict[str, dict[str, float]]] = {}
    for p in perspectives:
        c_map = {s: (costs_by_payer[s]["health_system"] if p == "health_system" else sum(costs_by_payer[s].values())) for s in strategies}
        persp_res[p] = {s: {"cost": c_map[s], "health": health_rel[s]} for s in strategies}
    return persp_res


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _verify_manifest_digests(bdir: str) -> tuple[int, list[str]]:
    """Verify canonical in-bundle paths, symlink refusal, required files, and SHA-256 digests
    BEFORE executing any engine code."""
    mismatches: list[str] = []
    n_checks = 0
    manifest_p = os.path.join(bdir, "manifest.json")
    if os.path.islink(manifest_p) or not os.path.isfile(manifest_p):
        return 0, ["missing or symlinked manifest.json"]
    manifest = json.load(open(manifest_p, encoding="utf-8"))
    files_map = manifest.get("files") if isinstance(manifest.get("files"), Mapping) else {}
    for req_rel in ("model_math.py", "reproduce.py", "parameters/frozen_state.json", "engine/contract.py"):
        if req_rel not in files_map:
            mismatches.append(f"manifest missing required entry: {req_rel}")
    bdir_real = os.path.realpath(bdir)
    for rel, exp_sha in sorted(files_map.items()):
        n_checks += 1
        rel_s = str(rel)
        if os.path.isabs(rel_s) or ".." in rel_s.replace("\\\\", "/").split("/"):
            mismatches.append(f"unsafe manifest path: {rel_s}")
            continue
        fp = os.path.join(bdir, rel_s)
        if os.path.islink(fp):
            mismatches.append(f"symlink refused: {rel_s}")
            continue
        if not os.path.isfile(fp):
            mismatches.append(f"missing file: {rel_s}")
            continue
        if not os.path.realpath(fp).startswith(bdir_real + os.sep):
            mismatches.append(f"path escapes bundle root: {rel_s}")
            continue
        if _sha256_file(fp) != exp_sha:
            mismatches.append(f"sha256 mismatch: {rel_s}")
    return n_checks, mismatches


def verify_bundle(bundle_dir: str, *, rtol: float = 1e-4, atol: float = 1e-6) -> dict[str, Any]:
    """Verify manifest SHA-256 digests BEFORE loading/running engine code, then check numerical parity."""
    bdir = os.path.abspath(bundle_dir)
    n_checks, mismatches = _verify_manifest_digests(bdir)
    if mismatches:
        return {"ok": False, "n_checks": n_checks, "mismatches": mismatches, "computed_cea": {}}

    state = json.load(open(os.path.join(bdir, "parameters", "frozen_state.json"), encoding="utf-8"))
    out_u = evaluate_point(bdir, state)

    def _close(label: str, got: float, exp: float) -> None:
        nonlocal n_checks
        n_checks += 1
        if not math.isfinite(got) or abs(got - exp) > max(atol, rtol * max(abs(exp), 1.0)):
            mismatches.append(f"{label}: computed {got:.6g} != expected {exp:.6g}")

    computed_cea = {}
    if state.get("expected_cea"):
        computed_cea = evaluate_cea(bdir, state, out_u)
        for p, s_map in state["expected_cea"].items():
            for s, vals in s_map.items():
                _close(f"cea.{p}.{s}.cost", computed_cea[p][s]["cost"], float(vals["cost"]))
                _close(f"cea.{p}.{s}.health", computed_cea[p][s]["health"], float(vals["health"]))

    if state.get("expected_point_comparator") and not state.get("burden_anchored"):
        comp = str(state.get("comparator") or "none")
        for oc, exp_v in state["expected_point_comparator"].items():
            got_v = sum(float(u["y"][comp][oc]) for u in out_u.values() if comp in u["y"] and oc in u["y"][comp])
            _close(f"point.comparator.{oc}", got_v, float(exp_v))

    return {
        "ok": len(mismatches) == 0,
        "n_checks": n_checks,
        "mismatches": mismatches,
        "computed_cea": computed_cea,
    }
'''


def _reproduce_source() -> str:
    """Standalone CLI for verifying the exported `model_bundle/` with `PYTHONPATH=""`.
    Verifies manifest paths & SHA-256 digests BEFORE importing `model_math.py` or engine code."""
    return '''#!/usr/bin/env python3
"""Offline standalone verification CLI for `model_bundle/`.

Run completely offline with zero external harness dependencies:
    PYTHONPATH="" python3 reproduce.py --verify
    PYTHONPATH="" python3 reproduce.py --verify --json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys

BUNDLE_DIR = os.path.dirname(os.path.abspath(__file__))


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _pre_import_verify(bdir: str) -> tuple[int, list[str]]:
    """Fail closed on any missing, symlinked, escaping, or tampered bundle file BEFORE importing code."""
    mismatches: list[str] = []
    n_checks = 0
    manifest_p = os.path.join(bdir, "manifest.json")
    if os.path.islink(manifest_p) or not os.path.isfile(manifest_p):
        return 0, ["missing or symlinked manifest.json"]
    manifest = json.load(open(manifest_p, encoding="utf-8"))
    files_map = manifest.get("files") if isinstance(manifest.get("files"), dict) else {}
    for req_rel in ("model_math.py", "reproduce.py", "parameters/frozen_state.json", "engine/contract.py"):
        if req_rel not in files_map:
            mismatches.append(f"manifest missing required entry: {req_rel}")
    bdir_real = os.path.realpath(bdir)
    for rel, exp_sha in sorted(files_map.items()):
        n_checks += 1
        rel_s = str(rel)
        if os.path.isabs(rel_s) or ".." in rel_s.replace("\\\\", "/").split("/"):
            mismatches.append(f"unsafe manifest path: {rel_s}")
            continue
        fp = os.path.join(bdir, rel_s)
        if os.path.islink(fp):
            mismatches.append(f"symlink refused: {rel_s}")
            continue
        if not os.path.isfile(fp):
            mismatches.append(f"missing file: {rel_s}")
            continue
        if not os.path.realpath(fp).startswith(bdir_real + os.sep):
            mismatches.append(f"path escapes bundle root: {rel_s}")
            continue
        if _sha256_file(fp) != exp_sha:
            mismatches.append(f"sha256 mismatch: {rel_s}")
    return n_checks, mismatches


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Verify standalone model bundle offline.")
    ap.add_argument("--verify", action="store_true", help="Verify manifest digests and numerical parity")
    ap.add_argument("--json", action="store_true", help="Emit JSON output")
    ap.add_argument("--rtol", type=float, default=1e-4, help="Relative numerical tolerance")
    args = ap.parse_args(argv)

    n_pre, pre_bad = _pre_import_verify(BUNDLE_DIR)
    if pre_bad:
        res = {"ok": False, "n_checks": n_pre, "mismatches": pre_bad, "computed_cea": {}}
    else:
        if BUNDLE_DIR not in sys.path:
            sys.path.insert(0, BUNDLE_DIR)
        import model_math  # noqa: PLC0415
        res = model_math.verify_bundle(BUNDLE_DIR, rtol=args.rtol)

    if args.json:
        print(json.dumps(res, indent=2, default=str))
    else:
        status = "PASS" if res["ok"] else "FAIL"
        print(f"[reproduce] {status}: {res['n_checks']} check(s), {len(res['mismatches'])} mismatch(es)")
        for m in res["mismatches"]:
            print(f"  - {m}")
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
'''


def export_run(run_dir: str, *, verify: bool = False) -> dict[str, Any]:
    """Export a completed `run_dir` into `<run_dir>/model_bundle/` and optionally self-verify isolated."""
    sio = _sio()
    man_bytes, _ = sio.read_nofollow(run_dir, "analysis/manifest.json")
    manifest = json.loads(man_bytes.decode("utf-8"))
    if manifest.get("status") != "complete":
        raise ValueError(f"export_bundle: analysis/manifest.json status is {manifest.get('status')!r}, expected 'complete'")
    source_manifest_sha = _sha256_bytes(man_bytes)

    from toolkit.spec import schema
    spec = schema.load(os.path.join(run_dir, "decision_spec.yaml"))
    spec_raw = spec.raw

    eng_art_full = _read_yaml_rel(run_dir, "analysis/engine.yaml") or {}
    eng_art = eng_art_full.get("data") if isinstance(eng_art_full.get("data"), dict) else eng_art_full
    cal_art_full = _read_yaml_rel(run_dir, "analysis/calibration.yaml") or {}
    cal_art = cal_art_full.get("data") if isinstance(cal_art_full.get("data"), dict) else cal_art_full
    cea_art_full = _read_yaml_rel(run_dir, "analysis/cost_effectiveness.yaml") or {}
    cea_art = cea_art_full.get("data") if isinstance(cea_art_full.get("data"), dict) else None
    pt_art_full = _read_yaml_rel(run_dir, "analysis/point.yaml") or {}
    pt_art = pt_art_full.get("data") if isinstance(pt_art_full.get("data"), dict) else None
    uq_art_full = _read_yaml_rel(run_dir, "analysis/uncertainty.yaml") or {}
    uq_art = uq_art_full.get("data") if isinstance(uq_art_full.get("data"), dict) else None

    eng_files, eng_meta = _resolve_engine_files(run_dir, spec, eng_art)

    # Resolve exact frozen theta0 and z0
    theta0: dict[str, float] = {}
    for p in (eng_art.get("parameters") or []):
        if isinstance(p, dict) and p.get("name") is not None and p.get("value") is not None:
            theta0[str(p["name"])] = float(p["value"])
    for nm, sv in (eng_art.get("spec_values") or {}).items():
        if isinstance(sv, dict) and sv.get("value") is not None:
            theta0[str(nm)] = float(sv["value"])
    for nm, val in (cal_art.get("theta") or {}).items():
        if val is not None:
            theta0[str(nm)] = float(val)

    z0: dict[str, float | None] = {}
    for uid, urec in (cal_art.get("units") or {}).items():
        if isinstance(urec, dict):
            z0[str(uid)] = None if urec.get("z") is None else float(urec["z"])

    cal_cfg = spec_raw.get("calibration") or {}
    du = spec_raw["decision_units"]
    hz = spec_raw["horizon"]
    obj_h = (spec_raw.get("objective") or {}).get("horizon") or [hz["start"], hz["stop"]]
    ce_cfg = spec_raw.get("cost_effectiveness")
    if isinstance(ce_cfg, dict) and isinstance(ce_cfg.get("time_horizon"), dict):
        win = [float(ce_cfg["time_horizon"]["start"]), float(ce_cfg["time_horizon"]["stop"])]
    else:
        win = [float(obj_h[0]), float(obj_h[1])]

    pk_map = spec.packages()
    packages_eng = {name: spec.engine_package(cs) for name, cs in pk_map.items()}
    package_components = {name: sorted(str(c) for c in cs) for name, cs in pk_map.items()}

    expected_cea: dict[str, dict[str, dict[str, float]]] = {}
    if isinstance(cea_art, dict) and isinstance(cea_art.get("perspectives"), dict):
        for p_name, pdoc in cea_art["perspectives"].items():
            if isinstance(pdoc, dict) and isinstance(pdoc.get("strategies"), dict):
                expected_cea[str(p_name)] = {
                    str(s): {"cost": float(r["cost"]), "health": float(r["health"])}
                    for s, r in pdoc["strategies"].items()
                    if isinstance(r, dict) and r.get("cost") is not None and r.get("health") is not None
                }

    lt_rel = None
    if isinstance(ce_cfg, dict):
        lt_raw = (ce_cfg.get("health_measure") or {}).get("life_table")
        lt_s = lt_raw.get("csv") if isinstance(lt_raw, dict) else (lt_raw if isinstance(lt_raw, str) else None)
        if isinstance(lt_s, str) and lt_s.strip():
            lt_rel = os.path.normpath(lt_s).replace(os.sep, "/")

    cal_scale = cal_cfg.get("scale")
    if cal_scale not in ("log", "linear"):
        try:
            cal_scale = schema.resolved_scale(spec)
        except Exception:  # noqa: BLE001
            cal_scale = "linear"
    raw_cost_outs = (spec_raw.get("analysis") or {}).get("cost_outputs") or {}
    norm_cost_outs: dict[str, str] = {}
    if isinstance(raw_cost_outs, Mapping):
        for cname, drv_raw in raw_cost_outs.items():
            if isinstance(drv_raw, Mapping) and drv_raw.get("cost_driver"):
                norm_cost_outs[str(cname)] = str(drv_raw["cost_driver"])
            elif isinstance(drv_raw, str) and drv_raw.strip():
                norm_cost_outs[str(cname)] = drv_raw.strip()
    hz_windows: dict[str, list[float]] = {}
    try:
        sp_hz = spec.horizon()
        win = [float(sp_hz.window[0]), float(sp_hz.window[1])]
        hz_windows = {str(k): [float(v[0]), float(v[1])] for k, v in (sp_hz.windows or {}).items()}
    except Exception:  # noqa: BLE001
        hz_windows = {}
    burden_art_full = _read_yaml_rel(run_dir, "analysis/burden_anchor.yaml") or {}
    burden_art = burden_art_full.get("data") if isinstance(burden_art_full.get("data"), dict) else burden_art_full
    burden_anchored = bool(isinstance(burden_art, Mapping) and (burden_art.get("rows") or burden_art.get("anchored")))
    burden_anchor_payload: dict[str, Any] | None = None
    if burden_anchored and isinstance(burden_art, Mapping):
        unit_factors: dict[str, dict[str, float]] = {}
        try:
            u_rows = spec.units()
        except Exception:  # noqa: BLE001
            u_rows = []
        uid_k = str(du["id"])
        for br in (burden_art.get("rows") or []):
            if not isinstance(br, Mapping):
                continue
            oc = str(br.get("outcome") or "")
            fac = br.get("factor")
            if not oc or not isinstance(fac, (int, float)) or isinstance(fac, bool):
                continue
            gcol = str(br.get("group_by") or "")
            gval = str(br.get("group") or "*")
            for ur in u_rows:
                uid_s = str(ur.get(uid_k, ""))
                if not uid_s:
                    continue
                if gval == "*" or str(ur.get(gcol, "")) == gval:
                    unit_factors.setdefault(uid_s, {})[oc] = float(fac)
        if unit_factors:
            burden_anchor_payload = {
                "unit_factors": unit_factors,
                "cost_scaling": dict(burden_art.get("cost_scaling") or {}),
            }
    exp_pt_comp = None
    if isinstance(pt_art, dict):
        exp_pt_comp = pt_art.get("comparator_total") or pt_art.get("comparator")
    direct_seed = int(((spec_raw.get("analysis") or {}).get("direct") or {}).get("seed", 1))

    frozen_state: dict[str, Any] = {
        "schema": "model_bundle_state/1",
        "engine": eng_meta,
        "theta0": theta0,
        "z0": z0,
        "direct_seed": direct_seed,
        "calibration_method": cal_art.get("method") or cal_cfg.get("method") or "none",
        "calibration_attribute": cal_cfg.get("attribute"),
        "calibration_scale": cal_scale,
        "units_csv_rel": os.path.normpath(str(du["csv"])).replace(os.sep, "/"),
        "uid_col": str(du["id"]),
        "populations": du["populations"],
        "engine_attributes": du.get("engine_attributes") or {},
        "horizon": {"start": float(hz["start"]), "stop": float(hz["stop"]), "window": win, "windows": hz_windows},
        "packages": packages_eng,
        "package_components": package_components,
        "cost_outputs": norm_cost_outs,
        "outcomes": list(spec.outcomes()),
        "comparator": str((spec_raw.get("comparator") or {}).get("package") or "none"),
        "options": {
            "components": (spec_raw.get("options") or {}).get("components") or {},
            "populations": (spec_raw.get("options") or {}).get("populations") or {},
            "prices": (spec_raw.get("options") or {}).get("prices") or {},
            "cost_items": (spec_raw.get("options") or {}).get("cost_items") or [],
        },
        "cost_effectiveness": ce_cfg if isinstance(ce_cfg, dict) else None,
        "life_table_rel": lt_rel,
        "expected_cea": expected_cea or None,
        "expected_point_comparator": exp_pt_comp,
        "burden_anchored": burden_anchored,
        "burden_anchor": burden_anchor_payload,
        "uncertainty_summary": (
            {k: uq_art.get(k) for k in ("draws", "seed", "label", "covers", "excludes") if k in uq_art}
            if isinstance(uq_art, dict) else None
        ),
    }

    # Remove any prior files under model_bundle/ via safe_io (refusing symlinks) so stale engine/input files
    # never survive rebuilds, without calling unreviewed shutil.rmtree.
    def _purge_files_nofollow(rel_dir: str) -> None:
        try:
            names = sio.listdir_nofollow(run_dir, rel_dir)
        except FileNotFoundError:
            return
        for nm in names:
            sub = f"{rel_dir}/{nm}"
            abs_sub = os.path.join(run_dir, sub)
            if os.path.islink(abs_sub):
                raise ValueError(f"export_bundle: refused symlink inside {BUNDLE_DIR_REL}: {sub}")
            if os.path.isdir(abs_sub):
                _purge_files_nofollow(sub)
            else:
                sio.remove_nofollow(run_dir, sub, missing_ok=True)

    b_abs = os.path.join(run_dir, BUNDLE_DIR_REL)
    if os.path.islink(b_abs):
        raise ValueError(f"export_bundle: refused symlinked {BUNDLE_DIR_REL}")
    if os.path.isdir(b_abs):
        _purge_files_nofollow(BUNDLE_DIR_REL)

    written: dict[str, str] = {}

    def _put(sub_rel: str, data: bytes) -> None:
        norm = sub_rel.replace(os.sep, "/").lstrip("/")
        sio.write_nofollow(run_dir, f"{BUNDLE_DIR_REL}/{norm}", data, atomic=True)
        written[norm] = _sha256_bytes(data)

    # 1. Engine files + standalone read-only copy of contract.py
    from toolkit.engines import contract as _contract_mod
    with open(os.path.abspath(inspect.getfile(_contract_mod)), "rb") as f:
        _put("engine/contract.py", f.read())
    for fname, fbytes in sorted(eng_files.items()):
        _put(f"engine/{fname}", fbytes)

    # 2. Frozen spec, optional dossier, and cited input CSVs
    spec_bytes, _ = sio.read_nofollow(run_dir, "decision_spec.yaml")
    _put("inputs/decision_spec.yaml", spec_bytes)
    if os.path.isfile(os.path.join(run_dir, "evidence_dossier.yaml")):
        dos_bytes, _ = sio.read_nofollow(run_dir, "evidence_dossier.yaml")
        _put("inputs/evidence_dossier.yaml", dos_bytes)
    for csv_rel in _collect_input_csvs(spec_raw):
        if os.path.isfile(os.path.join(run_dir, csv_rel)):
            cbytes, _ = sio.read_nofollow(run_dir, csv_rel)
            _put(f"inputs/{csv_rel}", cbytes)

    # 3. Frozen state, standalone model_math.py, and reproduce.py
    _put("parameters/frozen_state.json", json.dumps(frozen_state, indent=2, sort_keys=True, default=str).encode("utf-8"))
    _put("model_math.py", _model_math_source(str(eng_meta.get("module") or "engine")).encode("utf-8"))
    _put("reproduce.py", _reproduce_source().encode("utf-8"))

    # 4. Content-addressed bundle manifest
    bundle_manifest = {
        "schema": "model_bundle_manifest/1",
        "producer": PRODUCER,
        "source_analysis_manifest_sha256": source_manifest_sha,
        "files": dict(sorted(written.items())),
    }
    sio.write_nofollow(
        run_dir,
        f"{BUNDLE_DIR_REL}/manifest.json",
        json.dumps(bundle_manifest, indent=2, sort_keys=True).encode("utf-8"),
        atomic=True,
    )

    out: dict[str, Any] = {
        "bundle_dir": os.path.join(run_dir, BUNDLE_DIR_REL),
        "n_files": len(written) + 1,
        "source_analysis_manifest_sha256": source_manifest_sha,
    }
    if verify:
        v = verify_isolated(out["bundle_dir"])
        out["verified"] = v
        if not v.get("ok"):
            raise RuntimeError(f"export_bundle: isolated verification failed: {v}")
    return out


def verify_isolated(bundle_dir: str, *, timeout_s: int = 60) -> dict[str, Any]:
    """Run `reproduce.py --verify --json` in a subprocess with `PYTHONPATH=""` (zero harness access)."""
    env = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "PYTHONPATH": "",
        "PYTHONNOUSERSITE": "1",
    }
    proc = subprocess.run(
        [sys.executable, "reproduce.py", "--verify", "--json"],
        cwd=os.path.abspath(bundle_dir),
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout_s,
    )
    if proc.returncode != 0:
        try:
            payload = json.loads(proc.stdout)
        except ValueError:
            payload = {"ok": False, "returncode": proc.returncode, "stderr": proc.stderr[-500:], "stdout": proc.stdout[-500:]}
        payload.setdefault("ok", False)
        return payload
    return json.loads(proc.stdout)


def _self_test() -> int:
    import tempfile
    from toolkit.analysis import run as ARUN
    from toolkit.spec import cea as CEASPEC

    fails: list[str] = []

    def ok(cond: bool, msg: str) -> None:
        print(("PASS " if cond else "FAIL ") + msg)
        if not cond:
            fails.append(msg)

    # EB1: export standalone CEA run (ToyEngine) and verify isolated reproduction with PYTHONPATH=""
    with tempfile.TemporaryDirectory() as td:
        raw = CEASPEC.toy_cea_spec(td, standalone=True)
        raw["uncertainty"] = {
            "draws": 6, "seed": 5,
            "sources": [{"kind": "engine_parameters"}, {"kind": "health_weights"}],
            "excluded": [
                {"kind": "calibration", "reason": "toy export test"},
                {"kind": "costs", "reason": "fixed prices"},
                {"kind": "emulator", "reason": "direct"},
                {"parameter": "synergy", "reason": "toy export test"},
            ],
        }
        with open(os.path.join(td, "decision_spec.yaml"), "w", encoding="utf-8") as f:
            yaml.safe_dump(raw, f, sort_keys=False)
        ARUN.run(td, "decision_spec.yaml", draws=6, unsigned=True, log=lambda *_: None)
        exp = export_run(td, verify=True)
        v = exp["verified"]
        ok(v["ok"] and v["n_checks"] >= 10 and not v["mismatches"],
           f"EB1 standalone CEA bundle exports & passes isolated PYTHONPATH='' verification ({v['n_checks']} checks)")

        # EB2: tampering a single byte in frozen_state.json causes isolated verify to fail closed
        fs_p = os.path.join(exp["bundle_dir"], "parameters", "frozen_state.json")
        orig = open(fs_p, "rb").read()
        with open(fs_p, "wb") as f:
            f.write(orig + b"\n")
        v_bad = verify_isolated(exp["bundle_dir"])
        ok(not v_bad["ok"] and any("sha256 mismatch" in m for m in v_bad.get("mismatches") or []),
           f"EB2 tampering frozen_state.json fails closed ({v_bad.get('mismatches')})")

    # EB3: incomplete analysis/manifest.json refuses export fail-closed
    with tempfile.TemporaryDirectory() as td3:
        os.makedirs(os.path.join(td3, "analysis"), exist_ok=True)
        with open(os.path.join(td3, "analysis", "manifest.json"), "w", encoding="utf-8") as f:
            json.dump({"status": "running"}, f)
        caught = ""
        try:
            export_run(td3)
        except ValueError as exc:
            caught = str(exc)
        ok("expected 'complete'" in caught, f"EB3 incomplete manifest refused fail-closed ({caught})")

    # EB4: calibrated multi-unit likelihood CEA run reproduces calibrated z0 and multi-perspective costs offline
    with tempfile.TemporaryDirectory() as td4:
        raw4 = CEASPEC.toy_cea_spec(td4, standalone=True)
        with open(os.path.join(td4, "units.csv"), "w", encoding="utf-8") as f:
            f.write("id,pop,x\nu1,10000,0.0\nu2,12000,0.4\n")
        with open(os.path.join(td4, "cal.csv"), "w", encoding="utf-8") as f:
            f.write("unit,start,stop,package,observed,exposure\n")
            f.write("u1,2026,2027,none,2400,10000\n")
            f.write("u2,2026,2027,none,3800,12000\n")
        raw4["calibration"] = {
            "method": "likelihood", "attribute": "x", "range": [-3.0, 3.0], "scale": "linear", "parameters": [],
            "targets": {"csv": "cal.csv", "unit": "unit", "start": "start", "stop": "stop",
                        "package": "package", "observed": "observed", "exposure": "exposure", "outcome": "cases"},
        }
        raw4["uncertainty"] = {
            "draws": 6, "seed": 9,
            "sources": [{"kind": "calibration"}, {"kind": "health_weights"}],
            "excluded": [
                {"kind": "engine_parameters", "reason": "toy export test"},
                {"kind": "costs", "reason": "fixed prices"},
                {"kind": "emulator", "reason": "direct"},
                {"parameter": "synergy", "reason": "toy export test"},
            ],
        }
        with open(os.path.join(td4, "decision_spec.yaml"), "w", encoding="utf-8") as f:
            yaml.safe_dump(raw4, f, sort_keys=False)
        ARUN.run(td4, "decision_spec.yaml", draws=6, unsigned=True, log=lambda *_: None)
        exp4 = export_run(td4, verify=True)
        v4 = exp4["verified"]
        st4 = json.load(open(os.path.join(exp4["bundle_dir"], "parameters", "frozen_state.json"), encoding="utf-8"))
        ok(v4["ok"] and not v4["mismatches"] and set(st4["z0"]) == {"u1", "u2"}
           and os.path.isfile(os.path.join(exp4["bundle_dir"], "inputs", "cal.csv")),
           f"EB4 calibrated multi-unit bundle exports z0 + cal.csv & verifies offline ({v4['n_checks']} checks)")

        # EB5: tamper detection runs BEFORE importing model_math.py / engine code, and re-export purges stale files
        marker_p = os.path.join(td4, "tamper_import_marker.txt")
        mm_p = os.path.join(exp4["bundle_dir"], "model_math.py")
        orig_mm = open(mm_p, encoding="utf-8").read()
        with open(mm_p, "w", encoding="utf-8") as f:
            f.write(f"open({marker_p!r}, 'w').write('RAN')\n" + orig_mm)
        v5 = verify_isolated(exp4["bundle_dir"])
        stale_p = os.path.join(exp4["bundle_dir"], "stale_leftover.txt")
        with open(stale_p, "w", encoding="utf-8") as f:
            f.write("stale")
        export_run(td4, verify=True)
        ok((not v5["ok"]) and any("sha256 mismatch" in m for m in v5.get("mismatches") or [])
           and not os.path.exists(marker_p) and not os.path.exists(stale_p),
           f"EB5 tamper fails BEFORE importing model_math.py and re-export removes stale files ({v5.get('mismatches')})")

    # EB6: analysis.cost_outputs dict mapping ({treated: {cost_driver: ...}}) + direct_seed verify offline
    with tempfile.TemporaryDirectory() as td6:
        raw6 = CEASPEC.toy_cea_spec(td6, standalone=True)
        raw6["analysis"]["cost_outputs"] = {"treated": {"cost_driver": "a_doses"}}
        raw6["analysis"]["direct"] = {"seed": 7}
        with open(os.path.join(td6, "decision_spec.yaml"), "w", encoding="utf-8") as f:
            yaml.safe_dump(raw6, f, sort_keys=False)
        ARUN.run(td6, "decision_spec.yaml", draws=4, unsigned=True, log=lambda *_: None)
        exp6 = export_run(td6, verify=True)
        st6 = json.load(open(os.path.join(exp6["bundle_dir"], "parameters", "frozen_state.json"), encoding="utf-8"))
        ok(exp6["verified"]["ok"] and st6["cost_outputs"] == {"treated": "a_doses"} and st6["direct_seed"] == 7,
           f"EB6 cost_outputs mapping & direct_seed verify cleanly offline ({exp6['verified']['n_checks']} checks)")

    # EB7: lifetime-YLL CEA (`deaths: lifetime` + `life_table` at r=3%) matches `cea.py` exactly (no ln(1+r) drift)
    with tempfile.TemporaryDirectory() as td7:
        raw7 = CEASPEC.toy_cea_spec(td7, standalone=True)
        with open(os.path.join(td7, "life_table.csv"), "w", encoding="utf-8") as f:
            f.write("sex,age,ex\nall,0,78.0\nall,50,32.0\nall,80,9.0\n")
        raw7["cost_effectiveness"]["time_horizon"]["deaths"] = "lifetime"
        raw7["cost_effectiveness"]["health_measure"]["life_table"] = {
            "csv": "life_table.csv", "age": "age", "remaining": "ex", "source": "toy life table",
        }
        raw7["cost_effectiveness"]["health_measure"]["age_at_event"] = {"all": 0.5}
        raw7["cost_effectiveness"]["health_measure"]["age_at_event_source"] = "toy midpoint"
        raw7["cost_effectiveness"]["health_measure"]["events"] = {"cases": {"death": True}}
        raw7["uncertainty"] = {
            "draws": 4, "seed": 11,
            "sources": [{"kind": "engine_parameters"}],
            "excluded": [
                {"kind": "calibration", "reason": "toy export test"},
                {"kind": "costs", "reason": "fixed prices"},
                {"kind": "emulator", "reason": "direct"},
                {"kind": "health_weights", "reason": "death-only YLL test"},
                {"parameter": "synergy", "reason": "toy export test"},
            ],
        }
        with open(os.path.join(td7, "decision_spec.yaml"), "w", encoding="utf-8") as f:
            yaml.safe_dump(raw7, f, sort_keys=False)
        ARUN.run(td7, "decision_spec.yaml", draws=4, unsigned=True, log=lambda *_: None)
        exp7 = export_run(td7, verify=True)
        ok(exp7["verified"]["ok"] and not exp7["verified"]["mismatches"],
           f"EB7 lifetime-YLL CEA bundle verifies to cea.py precision ({exp7['verified']['n_checks']} checks)")

    # EB8: built engine defining convenience run() with partial meta.age_shares obeys BE14 authoritative age_shares
    with tempfile.TemporaryDirectory() as td8:
        os.makedirs(os.path.join(td8, "engine"), exist_ok=True)
        os.makedirs(os.path.join(td8, "inputs"), exist_ok=True)
        os.makedirs(os.path.join(td8, "parameters"), exist_ok=True)
        from toolkit.engines import contract as _c_mod
        with open(os.path.abspath(inspect.getfile(_c_mod)), "rb") as f:
            open(os.path.join(td8, "engine", "contract.py"), "wb").write(f.read())
        eng_py = (
            "from toolkit.engines.contract import EngineCard, Outcomes, ParamSpec\n"
            "class Model:\n"
            "    def describe(self):\n"
            "        return EngineCard(name='built:t8', version='1.0', mechanisms=['m'], components={},\n"
            "            unit_attributes={}, outputs={'per_capita': ['cases'], 'windows': [], 'cost_drivers': []},\n"
            "            age_groups=['g0', 'g1', 'g2'], valid_ranges={}, fitted={}, benchmarks=[], notes=[])\n"
            "    def parameters(self):\n"
            "        return [ParamSpec(name='r', value=0.1, kind='fixed', units='1')]\n"
            "    def evaluate(self, params, unit, package, horizon):\n"
            "        return Outcomes(per_capita={'cases': {'g0': 0.3, 'g1': 0.6, 'g2': 0.9}},\n"
            "            windows={}, cost_drivers={}, meta={'age_shares': {'g0': 0.9, 'g2': 0.1}})\n"
            "    def run(self, params, unit, package, horizon, seed=0):\n"
            "        return self.evaluate(params, unit, package, horizon)\n"
        )
        open(os.path.join(td8, "engine", "engine.py"), "w", encoding="utf-8").write(eng_py)
        open(os.path.join(td8, "inputs", "u.csv"), "w", encoding="utf-8").write("id,pop\nu1,300\n")
        st8 = {
            "schema": "model_bundle_state/1",
            "engine": {"kind": "built", "build_kind": "closed_form", "module": "engine", "class_name": "Model", "config": {}},
            "theta0": {"r": 0.1}, "z0": {}, "direct_seed": 1,
            "calibration_method": "none", "calibration_attribute": None, "calibration_scale": "linear",
            "units_csv_rel": "u.csv", "uid_col": "id",
            "populations": {"all": {"age_groups": ["g0", "g1", "g2"], "column": "pop"}},
            "engine_attributes": {},
            "horizon": {"start": 2025.0, "stop": 2026.0, "window": [2025.0, 2026.0], "windows": {}},
            "packages": {"none": {}}, "package_components": {"none": []},
            "cost_outputs": {}, "outcomes": ["cases"], "comparator": "none",
            "options": {"components": {}, "populations": {"total": "pop"}, "prices": {}, "cost_items": []},
            "cost_effectiveness": None, "life_table_rel": None, "expected_cea": None,
            "expected_point_comparator": {"cases": 180.0}, "burden_anchored": False,
        }
        open(os.path.join(td8, "parameters", "frozen_state.json"), "w", encoding="utf-8").write(json.dumps(st8))
        open(os.path.join(td8, "model_math.py"), "w", encoding="utf-8").write(_model_math_source("engine"))
        open(os.path.join(td8, "reproduce.py"), "w", encoding="utf-8").write(_reproduce_source())
        files8 = {}
        for rel in ("engine/contract.py", "engine/engine.py", "inputs/u.csv", "parameters/frozen_state.json",
                    "model_math.py", "reproduce.py"):
            files8[rel] = _sha256_bytes(open(os.path.join(td8, rel), "rb").read())
        open(os.path.join(td8, "manifest.json"), "w", encoding="utf-8").write(json.dumps({"files": files8}))
        v8 = verify_isolated(td8)
        ok(v8["ok"] and not v8["mismatches"],
           f"EB8 built engine with convenience run() & partial age_shares obeys BE14 parity ({v8.get('mismatches')})")

        # EB9: burden_anchor per-unit factors + complete model meta.age_shares verify offline to zero mismatches
        td9 = os.path.join(td, "eb9_bundle")
        for sub in ("engine", "inputs", "parameters"):
            os.makedirs(os.path.join(td9, sub), exist_ok=True)
        open(os.path.join(td9, "engine", "contract.py"), "wb").write(
            open(os.path.join(ROOT, "toolkit", "engines", "contract.py"), "rb").read()
        )
        eng9_py = (
            "from toolkit.engines.contract import EngineCard, Outcomes, ParamSpec\n"
            "class Model:\n"
            "    def describe(self):\n"
            "        return EngineCard(name='built:eb9', version='0.1', mechanisms=['t'],\n"
            "            components={'c': [0, 1]}, unit_attributes={}, outputs={'per_capita': ['cases'], 'windows': [], 'cost_drivers': []},\n"
            "            age_groups=['g0', 'g1'], valid_ranges={})\n"
            "    def parameters(self):\n"
            "        return [ParamSpec('r', 0.1, 'fixed', '1', 0.0, 1.0, 't')]\n"
            "    def evaluate(self, params, unit, package, horizon):\n"
            "        return Outcomes(per_capita={'cases': {'g0': 1.0, 'g1': 0.1}}, windows={}, cost_drivers={},\n"
            "                        meta={'age_shares': {'g0': 0.1, 'g1': 0.9}})\n"
        )
        open(os.path.join(td9, "engine", "engine.py"), "w", encoding="utf-8").write(eng9_py)
        open(os.path.join(td9, "inputs", "u.csv"), "w", encoding="utf-8").write("id,pop\nu1,1000\n")
        # Raw cases = 1000 * (0.1*1.0 + 0.9*0.1) = 190.0; burden_anchor factor 0.8 -> 152.0
        st9 = dict(
            st8,
            populations={"all": {"age_groups": ["g0", "g1"], "column": "pop"}},
            burden_anchored=False,
            burden_anchor={"unit_factors": {"u1": {"cases": 0.8}}, "cost_scaling": {}},
            expected_point_comparator={"cases": 152.0},
        )
        open(os.path.join(td9, "parameters", "frozen_state.json"), "w", encoding="utf-8").write(json.dumps(st9))
        open(os.path.join(td9, "model_math.py"), "w", encoding="utf-8").write(_model_math_source("engine"))
        open(os.path.join(td9, "reproduce.py"), "w", encoding="utf-8").write(_reproduce_source())
        files9 = {
            rel: _sha256_bytes(open(os.path.join(td9, rel), "rb").read())
            for rel in ("engine/contract.py", "engine/engine.py", "inputs/u.csv", "parameters/frozen_state.json",
                        "model_math.py", "reproduce.py")
        }
        open(os.path.join(td9, "manifest.json"), "w", encoding="utf-8").write(json.dumps({"files": files9}))
        v9 = verify_isolated(td9)
        ok(v9["ok"] and not v9["mismatches"],
           f"EB9 burden_anchor unit_factors + complete model age_shares verify cleanly ({v9.get('mismatches')})")

    if fails:
        print(f"FAILED: {len(fails)} case(s)")
        return 1
    print("OK: all self-test cases passed.")
    return 0


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["--self-test"]:
        return _self_test()
    ap = argparse.ArgumentParser(description="Export a self-contained model_bundle/ from a completed run.")
    ap.add_argument("run_dir")
    ap.add_argument("--verify", action="store_true")
    a = ap.parse_args(argv)
    res = export_run(a.run_dir, verify=a.verify)
    print(json.dumps(res, indent=2, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
