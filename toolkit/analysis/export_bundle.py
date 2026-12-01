#!/usr/bin/env python3
"""Self-contained scientific model bundle exporter (PR 5 / PR 10a single-source-of-truth).

    python3 toolkit/analysis/export_bundle.py <run_dir> [--verify]
    python3 toolkit/analysis/export_bundle.py --self-test

Exports a compact, readable, zero-external-dependency `<run_dir>/model_bundle/` from a completed
`toolkit/analysis/run.py` or `toolkit/analysis/cea.py` directory so external reviewers, decision-makers,
`explore.py`, and blinded evaluators can inspect exact mechanistic equations, economic/discounting math,
frozen calibrated state, and reproduce deterministic outputs completely offline with `PYTHONPATH=""`:

    model_bundle/
      engine/
        contract.py          # read-only standalone copy of Engine/EngineCard/Outcomes dataclasses
        horizon.py           # read-only standalone copy of Horizon/DeliveryHorizon/make_horizon
        engine.py (+ closure)# verified built-engine snapshot or registered engine import closure
      inputs/
        decision_spec.yaml   # frozen spec + cited CSV input tables (all contained inside inputs/)
      parameters/
        frozen_state.json    # calibrated theta0, z0, strategies, anchor/YLL metadata, expected totals
      bundle_math.py         # verbatim byte-for-byte copy of toolkit/analysis/bundle_math.py
      model_math.py          # thin offline engine runner & CEA verifier importing bundle_math.py
      reproduce.py           # offline CLI (`--verify`, `--json`, `--json-out`)
      manifest.json          # SHA-256 digests of every exported file + verification status

Fail-closed guarantees:
- Requires `analysis/manifest.json` with `status == "complete"`.
- For agent-built engines, verifies the admitted snapshot via `toolkit.engines.built.snapshot.verify_admitted_engine()`.
- All writes under `run_dir/model_bundle/` go through `scripts/lib/safe_io.py:write_nofollow` (0 `write_audit` sites).
- Never names any disease, country, or intervention (`added_domain_terms == []`).
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import inspect
import json
import os
import subprocess
import sys
import tempfile
from typing import Any, Mapping

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

PRODUCER = "toolkit/analysis/export_bundle.py"
BUNDLE_DIR_REL = "model_bundle"
_JSON_MARKER = "__DMB_BUNDLE_JSON__:"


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


def _collect_input_csv_entries(run_dir: str, spec_raw: Mapping) -> dict[str, tuple[str, str]]:
    """Map raw spec CSV path -> `(abs_src_path, in_bundle_rel_under_inputs)`.

    Relative paths inside `run_dir` keep their normalized relative path; absolute paths are staged under
    `_ext/<sha8>_<basename>` so nothing inside `model_bundle/` can ever read outside the bundle directory.
    """
    entries: dict[str, tuple[str, str]] = {}
    run_real = os.path.realpath(run_dir)

    def _add(val: Any) -> None:
        if not isinstance(val, str) or not val.strip() or val in entries:
            return
        raw_s = val.strip()
        if os.path.isabs(raw_s):
            if os.path.isfile(raw_s):
                base = os.path.basename(raw_s)
                tag = hashlib.sha256(raw_s.encode("utf-8")).hexdigest()[:8]
                entries[raw_s] = (raw_s, f"_ext/{tag}_{base}")
            return
        norm = os.path.normpath(raw_s).replace(os.sep, "/")
        if norm.startswith(".."):
            return
        cand = os.path.join(run_dir, norm)
        if os.path.isfile(cand) and os.path.realpath(cand).startswith(run_real + os.sep):
            entries[raw_s] = (cand, norm)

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
    return entries


def _collect_registered_engine_closure(src_file: str) -> tuple[dict[str, bytes], str]:
    """Walk AST imports of a registered engine under `toolkit/engines/` so sibling modules (`model.py`,
    `vector.py`, `hooks.py`, `horizon.py`, etc.) are bundled offline with exact package layout.

    Returns `(files_map_under_engine_dir, dotted_module_under_toolkit_engines)`.
    """
    eng_root = os.path.realpath(os.path.join(ROOT, "toolkit", "engines"))
    src_real = os.path.realpath(src_file)
    files: dict[str, bytes] = {}

    if not src_real.startswith(eng_root + os.sep):
        base_py = os.path.basename(src_real)
        with open(src_real, "rb") as f:
            files[base_py] = f.read()
        return files, os.path.splitext(base_py)[0]

    rel_entry = os.path.relpath(src_real, eng_root).replace(os.sep, "/")
    entry_dotted = os.path.splitext(rel_entry)[0].replace("/", ".")
    queue: list[str] = [rel_entry]
    visited: set[str] = set()

    def _enqueue_dotted(dotted: str) -> None:
        parts = [p for p in dotted.split(".") if p]
        if not parts:
            return
        cand_py = os.path.join(eng_root, *parts) + ".py"
        if os.path.isfile(cand_py):
            rel = os.path.relpath(os.path.realpath(cand_py), eng_root).replace(os.sep, "/")
            if rel not in visited:
                queue.append(rel)
        cand_pkg = os.path.join(eng_root, *parts, "__init__.py")
        if os.path.isfile(cand_pkg):
            rel = os.path.relpath(os.path.realpath(cand_pkg), eng_root).replace(os.sep, "/")
            if rel not in visited:
                queue.append(rel)

    while queue:
        rel = queue.pop(0)
        if rel in visited or rel in ("contract.py", "horizon.py"):
            continue
        abs_p = os.path.join(eng_root, rel)
        if not os.path.isfile(abs_p):
            continue
        visited.add(rel)
        with open(abs_p, "rb") as f:
            raw = f.read()
        files[rel] = raw
        # Include package __init__.py files along ancestor directories if present
        cur_dir = os.path.dirname(rel)
        while cur_dir:
            init_rel = f"{cur_dir}/__init__.py"
            if init_rel not in visited and os.path.isfile(os.path.join(eng_root, init_rel)):
                queue.append(init_rel)
            cur_dir = os.path.dirname(cur_dir)
        # Parse AST imports under toolkit.engines.* and relative imports
        try:
            tree = ast.parse(raw.decode("utf-8"))
        except (UnicodeDecodeError, SyntaxError):
            continue
        pkg_parts = rel.split("/")[:-1]
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    nm = str(alias.name)
                    if nm.startswith("toolkit.engines."):
                        _enqueue_dotted(nm[len("toolkit.engines."):])
            elif isinstance(node, ast.ImportFrom):
                mod = str(node.module or "")
                if node.level > 0:
                    up = len(pkg_parts) - (node.level - 1)
                    if up >= 0:
                        base_parts = pkg_parts[:up]
                        if mod:
                            base_parts = base_parts + mod.split(".")
                        if base_parts:
                            _enqueue_dotted(".".join(base_parts))
                        for alias in node.names:
                            if alias.name != "*":
                                _enqueue_dotted(".".join(base_parts + [alias.name]))
                elif mod == "toolkit.engines":
                    for alias in node.names:
                        if alias.name != "*":
                            _enqueue_dotted(alias.name)
                elif mod.startswith("toolkit.engines."):
                    sub = mod[len("toolkit.engines."):]
                    _enqueue_dotted(sub)
                    for alias in node.names:
                        if alias.name != "*":
                            _enqueue_dotted(f"{sub}.{alias.name}")

    # Include sibling YAML card/priors if present in the engine's directory
    entry_dir = os.path.dirname(rel_entry)
    for sib in ("card.yaml", "priors.yaml", "decision_inputs.yaml"):
        sp = os.path.join(os.path.dirname(src_real), sib)
        if os.path.isfile(sp):
            rel_sib = f"{entry_dir}/{sib}" if entry_dir else sib
            with open(sp, "rb") as f:
                files[rel_sib] = f.read()
    return files, entry_dotted


def _resolve_engine_files(run_dir: str, spec, eng_art: Mapping | None) -> tuple[dict[str, bytes], dict[str, Any]]:
    """Return `(files_map, engine_meta)` mapping relative paths under `model_bundle/engine/` to raw bytes."""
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
        eng_cfg = {**default_cfg, **dict((spec_raw.get("engine") or {}).get("config") or {})}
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
    files, dotted_mod = _collect_registered_engine_closure(src_file)
    meta = {
        "kind": "registered",
        "module": dotted_mod,
        "class_name": cls_name,
        "ref": ref,
        "config": dict(eng_block.get("config") or {}),
    }
    return files, meta


def _model_math_source(engine_module: str) -> str:
    """Thin, readable offline engine runner & CEA verifier delegating all math to `./bundle_math.py`."""
    parts = [p for p in str(engine_module).split(".") if p]
    if not parts or not all(p.isidentifier() for p in parts):
        raise ValueError(f"export_bundle: invalid engine module path {engine_module!r}")
    dotted = ".".join(parts)
    return ('''#!/usr/bin/env python3
"""Standalone scientific model & cost-effectiveness evaluation module.

Self-contained reproduction module exported from a completed run. Runs completely offline with
`PYTHONPATH=""` and zero external orchestration dependencies, importing all discounting, YLL,
costing, BE14 age-share, and burden-anchor primitives from `./bundle_math.py`.
"""
from __future__ import annotations

import copy
import csv
import hashlib
import inspect
import json
import math
import os
import sys
import types
from typing import Any, Mapping

import bundle_math as BM


def _install_engine_pkg_shim(engine_dir: str) -> tuple[Any, Any]:
    """Register `./engine/` as the `toolkit.engines` package so bundled engines import offline."""
    abs_eng = os.path.abspath(engine_dir)
    if abs_eng not in sys.path:
        sys.path.insert(0, abs_eng)
    tk_mod = sys.modules.get("toolkit")
    if tk_mod is None or not hasattr(tk_mod, "__path__"):
        tk_mod = types.ModuleType("toolkit")
        tk_mod.__path__ = []
        sys.modules["toolkit"] = tk_mod
    eng_pkg = types.ModuleType("toolkit.engines")
    eng_pkg.__path__ = [abs_eng]
    eng_pkg.__package__ = "toolkit.engines"
    tk_mod.engines = eng_pkg
    sys.modules["toolkit.engines"] = eng_pkg
    import toolkit.engines.contract as local_contract  # noqa: PLC0415
    import toolkit.engines.horizon as local_horizon  # noqa: PLC0415
    eng_pkg.contract = local_contract
    eng_pkg.horizon = local_horizon
    return local_contract, local_horizon


def _opaque_id(salt: str, raw_id: str) -> str:
    return hashlib.sha256(f"{salt}:{raw_id}".encode("utf-8")).hexdigest()[:16]


class _BuiltModelAdapter:
    """Thin standalone wrapper adapting an agent-built `Model` (`evaluate` or `build_sim`+`read_outcomes`)
    to `Engine.run(params, unit, package, horizon, seed)` with BE14 `age_shares` & opaque-ID parity."""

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
        raw_attrs = copy.deepcopy(getattr(unit, "attributes", None) or {})
        auth_age_shares, from_harness = BM.compute_age_shares_with_source(groups, raw_attrs)
        opaque_u = self._contract.UnitSpec(_opaque_id("bundle", str(unit.id)), copy.deepcopy(raw_attrs))
        opaque_p = self._contract.Package(
            _opaque_id("bundle", str(package.id)),
            copy.deepcopy(getattr(package, "components", None) or {}),
        )
        if self._build_kind == "starsim_module" or (
            hasattr(self._model, "build_sim") and hasattr(self._model, "read_outcomes")
            and not hasattr(self._model, "evaluate")
        ):
            sim = self._model.build_sim(resolved, opaque_u, opaque_p, horizon)
            sim.pars.rand_seed = int(seed)
            sim.run()
            out = self._model.read_outcomes(sim, opaque_u, opaque_p, horizon)
        else:
            out = self._model.evaluate(resolved, opaque_u, opaque_p, horizon)
        meta = dict(out.meta or {})
        model_sh = meta.pop("age_shares", None)
        if from_harness:
            meta["age_shares"] = auth_age_shares
        else:
            norm_m = BM.normalize_age_vec(groups, model_sh)
            meta["age_shares"] = norm_m if norm_m is not None else auth_age_shares
        return self._contract.Outcomes(out.per_capita, out.windows, out.cost_drivers, meta)


def load_engine(bundle_dir: str, state: Mapping[str, Any]):
    """Instantiate the frozen mechanistic engine directly from `./engine/`."""
    engine_dir = os.path.join(os.path.abspath(bundle_dir), "engine")
    contract, _horizon_mod = _install_engine_pkg_shim(engine_dir)
    eng_info = state["engine"]
    cls_name = str(eng_info.get("class_name") or "")
    import toolkit.engines.__ENGINE_MOD__ as mod  # noqa: PLC0415
    cls = getattr(mod, cls_name, None) if cls_name else None
    if cls is None:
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
        raise RuntimeError("Could not locate Engine/Model class in ./engine/__ENGINE_MOD__")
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
    return inst'''.replace("__ENGINE_MOD__", dotted)) + '''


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


def evaluate_point(bundle_dir: str, state: Mapping[str, Any]) -> dict[str, Any]:
    """Run the frozen engine across all `(unit, strategy)` pairs at `(theta0, z0)`."""
    engine_dir = os.path.join(os.path.abspath(bundle_dir), "engine")
    contract, horizon_mod = _install_engine_pkg_shim(engine_dir)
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
    hz = horizon_mod.make_horizon(
        float(hz_cfg["start"]),
        float(hz_cfg["stop"]),
        (float(hz_cfg["window"][0]), float(hz_cfg["window"][1])),
        {str(k): list(v) for k, v in (hz_cfg.get("windows") or {}).items()},
        hz_cfg.get("delivery"),
    )
    direct_seed = int(state.get("direct_seed", 1))
    pops = state["populations"]
    attr_map = state.get("engine_attributes") or {}
    cost_outputs = state.get("cost_outputs") or {}
    yll_info = state.get("yll_weights")
    outcomes = list(state.get("outcomes") or [])
    if isinstance(yll_info, Mapping):
        if BM.YLL_OUT not in outcomes:
            outcomes.append(BM.YLL_OUT)
        if str(yll_info.get("dalys") or "dalys") in outcomes and BM.YLD_OUT not in outcomes:
            outcomes.append(BM.YLD_OUT)
    packages = state["packages"]
    ba = state.get("burden_anchor") if isinstance(state.get("burden_anchor"), Mapping) else None

    out_by_unit: dict[str, dict[str, Any]] = {}
    for row in unit_rows:
        uid = str(row[uid_col])
        attrs = _unit_attributes(row, attr_map)
        if cal_attr and uid in z0 and z0[uid] is not None:
            attrs[cal_attr] = _calibrated_value(z0[uid], cal_scale)
        uspec = contract.UnitSpec(uid, attrs)
        tot_pop = BM.total_unit_population(pops, row)
        y_u: dict[str, dict[str, float]] = {}
        yg_u: dict[str, dict[str, dict[str, float]]] = {}
        cost_u: dict[str, dict[str, float]] = {}
        for pname, pdict in packages.items():
            res = eng.run(theta0, uspec, contract.Package(pname, dict(pdict)), hz, direct_seed)
            pc = dict(res.per_capita)
            if isinstance(yll_info, Mapping):
                pc = BM.apply_with_yll(pc, yll_info, theta0)
            age_sh = (res.meta or {}).get("age_shares")
            if not isinstance(age_sh, Mapping):
                raise ValueError(f"unit {uid}, package {pname}: engine output missing meta.age_shares")
            gs = BM.group_sizes(age_sh, pops, row)
            y_u[pname] = {}
            yg_u[pname] = {}
            for oc in outcomes:
                if oc in pc:
                    by_g = {str(g): float(pc[oc][g]) * float(gs.get(g, 0.0)) for g in pc[oc]}
                    yg_u[pname][oc] = by_g
                    y_u[pname][oc] = sum(by_g.values())
            cost_u[pname] = {}
            for cname, drv_raw in cost_outputs.items():
                drv = str(drv_raw["cost_driver"]) if isinstance(drv_raw, Mapping) and "cost_driver" in drv_raw else str(drv_raw)
                if drv in res.cost_drivers:
                    cost_u[pname][cname] = float(res.cost_drivers[drv]) * tot_pop
        if ba is not None:
            fu = (ba.get("unit_factors") or {}).get(uid) or {}
            if fu:
                BM.apply_unit_burden_anchor(
                    y_u, yg_u, cost_u, fu,
                    cost_scaling=ba.get("cost_scaling") or {},
                    daly_comp=ba.get("daly_comp"),
                    daly_check=ba.get("daly_check"),
                    uid=uid,
                )
        out_by_unit[uid] = {"y": y_u, "y_group": yg_u, "cost": cost_u, "row": row}
    BM.apply_outcome_adjustments(out_by_unit, state.get("outcome_adjustments"), state.get("package_components") or {})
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
    df_c = BM.discount_uniform(t0, t1, r_c, byr)
    df_h = BM.discount_uniform(t0, t1, r_h, byr)
    df_start = (1.0 + r_c) ** (-(t0 - byr)) if r_c > 0.0 else 1.0
    df_annual = BM.discount_start_of_year(t0, t1, r_c, byr) / max(t1 - t0, 1e-12)

    life_table: list[tuple[float, float]] = []
    lt_rel = state.get("life_table_rel")
    if isinstance(lt_rel, str) and lt_rel:
        lt_path = os.path.join(bundle_dir, "inputs", lt_rel)
        if not os.path.isfile(lt_path):
            raise FileNotFoundError(f"missing bundled life_table: {lt_rel}")
        lt_cfg = (ce.get("health_measure") or {}).get("life_table")
        lt_age_col = lt_cfg.get("age") if isinstance(lt_cfg, Mapping) else None
        lt_rem_col = lt_cfg.get("remaining") if isinstance(lt_cfg, Mapping) else None
        with open(lt_path, newline="", encoding="utf-8") as f:
            rdr = csv.DictReader(f)
            cols = list(rdr.fieldnames or [])
            acol = lt_age_col if (lt_age_col in cols) else "age"
            ecol = lt_rem_col if (lt_rem_col in cols) else "remaining_years"
            if acol not in cols or ecol not in cols:
                raise ValueError(f"life_table missing declared columns ({acol!r}, {ecol!r}); found {cols}")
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
    comps_cfg = options.get("components") or {}
    pops_cfg = options.get("populations") or {}
    uid_col = state["uid_col"]

    evs_by_s: dict[str, dict[str, dict[str, float]]] = {s: {} for s in strategies}
    prog_by_s: dict[str, dict[str, float]] = {s: {} for s in strategies}
    for _uid, udat in out_by_unit.items():
        urow = udat["row"]
        cost_map = udat["cost"]
        for s in strategies:
            for oc, by_g in (udat["y_group"].get(s) or {}).items():
                slot = evs_by_s[s].setdefault(oc, {})
                for g, val in by_g.items():
                    slot[g] = slot.get(g, 0.0) + float(val)
            cs = set(pkg_comps.get(s) or ())
            for it in (options.get("cost_items") or []):
                if str(it["component"]) in cs:
                    cval = BM.item_cost_raw(
                        it, urow,
                        components=comps_cfg, populations=pops_cfg, prices=prices_cfg,
                        pkg_name=s, pkg_components=pkg_comps,
                        outcome_getter=lambda _u, pk, cm=cost_map: cm[pk],
                        floor=False, uid_col=uid_col,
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
            u_val = float(cc["value"]) * BM.price_factor(cc, prices_cfg)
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
                        rem_L = BM.interpolate_life_table(life_table, float(aae[g]))
                        hl += float(cnt) * BM.yll_discounted(rem_L, r_h) * df_h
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


def verify_bundle(bundle_dir: str, *, rtol: float = 1e-4, atol: float = 1e-6) -> dict[str, Any]:
    """Verify manifest SHA-256 digests BEFORE running engine code, then verify numerical parity."""
    bdir = os.path.abspath(bundle_dir)
    n_digest, mismatches = BM.verify_manifest_digests(bdir)
    if mismatches:
        return {
            "ok": False, "status": "failed_digests",
            "n_checks": n_digest, "n_digest_checks": n_digest, "n_numeric_checks": 0,
            "mismatches": mismatches, "computed_cea": {},
        }

    with open(os.path.join(bdir, "parameters", "frozen_state.json"), encoding="utf-8") as f:
        state = json.load(f)

    if str(state.get("evaluation") or "direct") == "emulator":
        return {
            "ok": True, "status": "skipped_emulator",
            "n_checks": n_digest, "n_digest_checks": n_digest, "n_numeric_checks": 0,
            "mismatches": [], "computed_cea": {},
        }

    out_u = evaluate_point(bdir, state)
    n_numeric = 0

    def _close(label: str, got: float, exp: float) -> None:
        nonlocal n_numeric
        n_numeric += 1
        if not math.isfinite(got) or abs(got - exp) > max(atol, rtol * max(abs(exp), 1.0)):
            mismatches.append(f"{label}: computed {got:.6g} != expected {exp:.6g}")

    computed_cea = {}
    if state.get("expected_cea"):
        computed_cea = evaluate_cea(bdir, state, out_u)
        for p, s_map in state["expected_cea"].items():
            for s, vals in s_map.items():
                _close(f"cea.{p}.{s}.cost", computed_cea[p][s]["cost"], float(vals["cost"]))
                _close(f"cea.{p}.{s}.health", computed_cea[p][s]["health"], float(vals["health"]))

    if state.get("expected_point_comparator"):
        comp = str(state.get("comparator") or "none")
        for oc, exp_v in state["expected_point_comparator"].items():
            got_v = sum(float(u["y"][comp][oc]) for u in out_u.values() if comp in u["y"] and oc in u["y"][comp])
            _close(f"point.comparator.{oc}", got_v, float(exp_v))

    if n_numeric == 0:
        mismatches.append("no numeric parity targets found in frozen_state.json (expected_cea / expected_point_comparator)")

    ok = len(mismatches) == 0
    return {
        "ok": ok,
        "status": "passed" if ok else "failed_numeric",
        "n_checks": n_digest + n_numeric,
        "n_digest_checks": n_digest,
        "n_numeric_checks": n_numeric,
        "mismatches": mismatches,
        "computed_cea": computed_cea,
    }
'''


def _reproduce_source() -> str:
    """Standalone CLI for verifying `model_bundle/` with `PYTHONPATH=""`.

    Verifies `manifest.json` paths & SHA-256 digests BEFORE importing `bundle_math.py`, `model_math.py`,
    or any engine code, and supports `--json-out` so stray engine stdout cannot corrupt JSON results.
    """
    return f'''#!/usr/bin/env python3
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
_JSON_MARKER = {_JSON_MARKER!r}


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _pre_import_verify(bdir: str) -> tuple[int, list[str]]:
    """Fail closed on any missing, symlinked, escaping, or tampered file BEFORE importing any bundle code."""
    mismatches: list[str] = []
    n_checks = 0
    manifest_p = os.path.join(bdir, "manifest.json")
    if os.path.islink(manifest_p) or not os.path.isfile(manifest_p):
        return 0, ["missing or symlinked manifest.json"]
    with open(manifest_p, encoding="utf-8") as f:
        manifest = json.load(f)
    files_map = manifest.get("files") if isinstance(manifest.get("files"), dict) else {{}}
    for req_rel in ("bundle_math.py", "model_math.py", "reproduce.py", "parameters/frozen_state.json", "engine/contract.py"):
        if req_rel not in files_map:
            mismatches.append(f"manifest missing required entry: {{req_rel}}")
    bdir_real = os.path.realpath(bdir)
    for rel, exp_sha in sorted(files_map.items()):
        n_checks += 1
        rel_s = str(rel)
        if os.path.isabs(rel_s) or ".." in rel_s.replace("\\\\", "/").split("/"):
            mismatches.append(f"unsafe manifest path: {{rel_s}}")
            continue
        fp = os.path.join(bdir, rel_s)
        if os.path.islink(fp):
            mismatches.append(f"symlink refused: {{rel_s}}")
            continue
        if not os.path.isfile(fp):
            mismatches.append(f"missing file: {{rel_s}}")
            continue
        if not os.path.realpath(fp).startswith(bdir_real + os.sep):
            mismatches.append(f"path escapes bundle root: {{rel_s}}")
            continue
        if _sha256_file(fp) != exp_sha:
            mismatches.append(f"sha256 mismatch: {{rel_s}}")
    return n_checks, mismatches


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Verify standalone model bundle offline.")
    ap.add_argument("--verify", action="store_true", help="Verify manifest digests and numerical parity")
    ap.add_argument("--json", action="store_true", help="Emit JSON output")
    ap.add_argument("--json-out", default="", help="Optional path to write JSON payload cleanly")
    ap.add_argument("--rtol", type=float, default=1e-4, help="Relative numerical tolerance")
    args = ap.parse_args(argv)

    n_pre, pre_bad = _pre_import_verify(BUNDLE_DIR)
    if pre_bad:
        res = {{
            "ok": False, "status": "failed_digests",
            "n_checks": n_pre, "n_digest_checks": n_pre, "n_numeric_checks": 0,
            "mismatches": pre_bad, "computed_cea": {{}},
        }}
    else:
        if BUNDLE_DIR not in sys.path:
            sys.path.insert(0, BUNDLE_DIR)
        import model_math  # noqa: PLC0415
        res = model_math.verify_bundle(BUNDLE_DIR, rtol=args.rtol)

    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2, default=str)
    if args.json:
        print(_JSON_MARKER + json.dumps(res, default=str))
    else:
        status = "PASS" if res["ok"] else "FAIL"
        print(
            f"[reproduce] {{status}} ({{res.get('status', '')}}): "
            f"{{res.get('n_digest_checks', 0)}} digest + {{res.get('n_numeric_checks', 0)}} numeric check(s), "
            f"{{len(res['mismatches'])}} mismatch(es)"
        )
        for m in res["mismatches"]:
            print(f"  - {{m}}")
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
'''


def export_run(run_dir: str, *, verify: bool = False, record_verification: bool = False) -> dict[str, Any]:
    """Export a completed `run_dir` into `<run_dir>/model_bundle/` and optionally self-verify isolated."""
    sio = _sio()
    man_bytes, _ = sio.read_nofollow(run_dir, "analysis/manifest.json")
    manifest = json.loads(man_bytes.decode("utf-8"))
    if manifest.get("status") != "complete":
        raise ValueError(f"export_bundle: analysis/manifest.json status is {manifest.get('status')!r}, expected 'complete'")
    source_manifest_sha = _sha256_bytes(man_bytes)

    from toolkit.spec import schema
    from toolkit.analysis import burden as BV
    from toolkit.analysis import outcome_adjust as OA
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

    # Resolve exact frozen theta0 (including spec values, external posterior_point, joint.best, and cal theta)
    theta0: dict[str, float] = {}
    for p in (eng_art.get("parameters") or []):
        if isinstance(p, dict) and p.get("name") is not None and p.get("value") is not None:
            theta0[str(p["name"])] = float(p["value"])
    for nm, sv in (eng_art.get("spec_values") or {}).items():
        if isinstance(sv, dict) and sv.get("value") is not None:
            theta0[str(nm)] = float(sv["value"])
    for nm, val in ((manifest.get("engine") or {}).get("posterior_point") or {}).items():
        if val is not None:
            theta0[str(nm)] = float(val)
    for nm, val in ((cal_art.get("joint") or {}).get("best") or {}).items():
        if val is not None:
            theta0[str(nm)] = float(val)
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
    obj_cfg = spec_raw.get("objective") or {}
    obj_h = obj_cfg.get("horizon") or [hz["start"], hz["stop"]]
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

    csv_entries = _collect_input_csv_entries(run_dir, spec_raw)
    raw_units_csv = str(du["csv"]).strip()
    units_csv_rel = csv_entries[raw_units_csv][1] if raw_units_csv in csv_entries else os.path.normpath(raw_units_csv).replace(os.sep, "/")

    lt_rel = None
    if isinstance(ce_cfg, dict):
        lt_raw = (ce_cfg.get("health_measure") or {}).get("life_table")
        lt_s = lt_raw.get("csv") if isinstance(lt_raw, dict) else (lt_raw if isinstance(lt_raw, str) else None)
        if isinstance(lt_s, str) and lt_s.strip():
            lt_key = lt_s.strip()
            lt_rel = csv_entries[lt_key][1] if lt_key in csv_entries else os.path.normpath(lt_key).replace(os.sep, "/")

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
    hz_delivery = None
    try:
        bw = BV.model_window(spec)
        sp_hz = spec.horizon({BV.WINDOW: bw["window"]} if bw else None)
        win = [float(sp_hz.window[0]), float(sp_hz.window[1])]
        hz_windows = {str(k): [float(v[0]), float(v[1])] for k, v in (sp_hz.windows or {}).items()}
        d_raw = getattr(sp_hz, "delivery", None)
        if d_raw is not None:
            hz_delivery = [float(d_raw[0]), float(d_raw[1])]
    except Exception:  # noqa: BLE001
        hz_windows = {}
        if isinstance(obj_cfg.get("delivery"), (list, tuple)) and len(obj_cfg["delivery"]) == 2:
            hz_delivery = [float(obj_cfg["delivery"][0]), float(obj_cfg["delivery"][1])]

    yll_info = BV.yll_weights(spec)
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
        anchored_outcomes: set[str] = set()
        for br in (burden_art.get("rows") or []):
            if not isinstance(br, Mapping):
                continue
            oc = str(br.get("outcome") or "")
            fac = br.get("factor")
            if not oc or not isinstance(fac, (int, float)) or isinstance(fac, bool):
                continue
            anchored_outcomes.add(oc)
            gcol = str(br.get("group_by") or "")
            gval = str(br.get("group") or "*")
            for ur in u_rows:
                uid_s = str(ur.get(uid_k, ""))
                if not uid_s:
                    continue
                if gval == "*" or str(ur.get(gcol, "")) == gval:
                    unit_factors.setdefault(uid_s, {})[oc] = float(fac)
        daly_comp, daly_check = None, None
        try:
            bcfg = BV.section(spec_raw)
            if isinstance(bcfg, Mapping):
                daly_comp, _ = BV._daly_composition(spec.outcomes(), bcfg, anchored_outcomes)
                daly_check, _ = BV._daly_check(spec.outcomes(), bcfg, anchored_outcomes)
        except Exception:  # noqa: BLE001
            daly_comp, daly_check = None, None
        if unit_factors:
            burden_anchor_payload = {
                "unit_factors": unit_factors,
                "cost_scaling": dict(burden_art.get("cost_scaling") or {}),
                "daly_comp": daly_comp,
                "daly_check": daly_check,
            }

    exp_pt_comp = None
    if isinstance(pt_art, dict):
        exp_pt_comp = pt_art.get("comparator_total") or pt_art.get("comparator")
    direct_seed = int(((spec_raw.get("analysis") or {}).get("direct") or {}).get("seed", 1))
    exp_kinds = list(((manifest.get("expected") or {}).get("kinds")) or [])
    evaluation_mode = "emulator" if "emulator" in exp_kinds else "direct"

    alloc_pops: dict[str, Any] = {}
    try:
        alloc_pops = dict((spec.alloc_spec().get("units") or {}).get("populations") or {})
    except Exception:  # noqa: BLE001
        alloc_pops = dict((spec_raw.get("options") or {}).get("populations") or {})

    frozen_state: dict[str, Any] = {
        "schema": "model_bundle_state/1",
        "evaluation": evaluation_mode,
        "engine": eng_meta,
        "theta0": theta0,
        "z0": z0,
        "direct_seed": direct_seed,
        "calibration_method": cal_art.get("method") or cal_cfg.get("method") or "none",
        "calibration_attribute": cal_cfg.get("attribute"),
        "calibration_scale": cal_scale,
        "units_csv_rel": units_csv_rel,
        "uid_col": str(du["id"]),
        "populations": du["populations"],
        "engine_attributes": du.get("engine_attributes") or {},
        "horizon": {
            "start": float(hz["start"]), "stop": float(hz["stop"]),
            "window": win, "windows": hz_windows, "delivery": hz_delivery,
        },
        "packages": packages_eng,
        "package_components": package_components,
        "cost_outputs": norm_cost_outs,
        "outcomes": list(spec.outcomes()),
        "yll_weights": yll_info,
        "outcome_adjustments": OA.config(spec_raw) or None,
        "comparator": str((spec_raw.get("comparator") or {}).get("package") or "none"),
        "options": {
            "components": (spec_raw.get("options") or {}).get("components") or {},
            "populations": alloc_pops,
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

    # 1. Engine files + verbatim contract.py + horizon.py + shared bundle_math.py
    from toolkit.engines import contract as _contract_mod
    from toolkit.engines import horizon as _horizon_mod
    from toolkit.analysis import bundle_math as _bm_mod
    with open(os.path.abspath(inspect.getfile(_contract_mod)), "rb") as f:
        _put("engine/contract.py", f.read())
    with open(os.path.abspath(inspect.getfile(_horizon_mod)), "rb") as f:
        _put("engine/horizon.py", f.read())
    with open(os.path.abspath(inspect.getfile(_bm_mod)), "rb") as f:
        _put("bundle_math.py", f.read())
    for fname, fbytes in sorted(eng_files.items()):
        _put(f"engine/{fname}", fbytes)

    # 2. Frozen spec, optional dossier, and cited input CSVs (contained strictly inside inputs/)
    spec_bytes, _ = sio.read_nofollow(run_dir, "decision_spec.yaml")
    _put("inputs/decision_spec.yaml", spec_bytes)
    if os.path.isfile(os.path.join(run_dir, "evidence_dossier.yaml")):
        dos_bytes, _ = sio.read_nofollow(run_dir, "evidence_dossier.yaml")
        _put("inputs/evidence_dossier.yaml", dos_bytes)
    seen_dest: set[str] = set()
    for raw_k, (abs_src, dest_rel) in csv_entries.items():
        if dest_rel in seen_dest:
            continue
        seen_dest.add(dest_rel)
        if os.path.isabs(raw_k):
            with open(abs_src, "rb") as f:
                cbytes = f.read()
        else:
            cbytes, _ = sio.read_nofollow(run_dir, dest_rel)
        _put(f"inputs/{dest_rel}", cbytes)

    # 3. Frozen state, thin standalone model_math.py, and reproduce.py
    _put("parameters/frozen_state.json", json.dumps(frozen_state, indent=2, sort_keys=True, default=str).encode("utf-8"))
    _put("model_math.py", _model_math_source(str(eng_meta.get("module") or "engine")).encode("utf-8"))
    _put("reproduce.py", _reproduce_source().encode("utf-8"))

    # 4. Content-addressed bundle manifest
    bundle_manifest: dict[str, Any] = {
        "schema": "model_bundle_manifest/1",
        "producer": PRODUCER,
        "source_analysis_manifest_sha256": source_manifest_sha,
        "evaluation": evaluation_mode,
        "verification": {"status": "unverified", "n_digest_checks": 0, "n_numeric_checks": 0, "mismatches": []},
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
    if verify or record_verification:
        v = verify_isolated(out["bundle_dir"])
        out["verified"] = v
        bundle_manifest["verification"] = {
            "status": str(v.get("status") or ("passed" if v.get("ok") else "failed")),
            "ok": bool(v.get("ok")),
            "n_digest_checks": int(v.get("n_digest_checks") or 0),
            "n_numeric_checks": int(v.get("n_numeric_checks") or 0),
            "mismatches": list(v.get("mismatches") or []),
        }
        sio.write_nofollow(
            run_dir,
            f"{BUNDLE_DIR_REL}/manifest.json",
            json.dumps(bundle_manifest, indent=2, sort_keys=True).encode("utf-8"),
            atomic=True,
        )
        if verify and not v.get("ok"):
            raise RuntimeError(f"export_bundle: isolated verification failed: {v}")
    return out


def verify_isolated(bundle_dir: str, *, timeout_s: int = 60) -> dict[str, Any]:
    """Run `reproduce.py --verify --json-out` in a subprocess with `PYTHONPATH=""` (zero harness access)."""
    env = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "PYTHONPATH": "",
        "PYTHONNOUSERSITE": "1",
    }
    with tempfile.TemporaryDirectory(prefix="ma-bundle-verify-") as tmpd:
        out_json = os.path.join(tmpd, "verify.json")
        try:
            proc = subprocess.run(
                [sys.executable, "reproduce.py", "--verify", "--json", "--json-out", out_json],
                cwd=os.path.abspath(bundle_dir),
                env=env,
                capture_output=True,
                text=True,
                timeout=timeout_s,
            )
        except subprocess.TimeoutExpired:
            return {
                "ok": False, "status": "timeout",
                "n_checks": 0, "n_digest_checks": 0, "n_numeric_checks": 0,
                "mismatches": [f"reproduce.py timed out after {timeout_s}s"],
            }
        if os.path.isfile(out_json):
            try:
                with open(out_json, encoding="utf-8") as f:
                    payload = json.load(f)
                if proc.returncode != 0:
                    payload.setdefault("ok", False)
                return payload
            except ValueError:
                pass
        for ln in reversed((proc.stdout or "").splitlines()):
            if ln.startswith(_JSON_MARKER):
                try:
                    payload = json.loads(ln[len(_JSON_MARKER):])
                    if proc.returncode != 0:
                        payload.setdefault("ok", False)
                    return payload
                except ValueError:
                    break
        return {
            "ok": False, "status": "subprocess_error",
            "returncode": proc.returncode,
            "n_checks": 0, "n_digest_checks": 0, "n_numeric_checks": 0,
            "mismatches": [f"reproduce.py rc={proc.returncode}"],
            "stderr": (proc.stderr or "")[-500:],
            "stdout": (proc.stdout or "")[-500:],
        }


def _self_test() -> int:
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
        man = json.load(open(os.path.join(exp["bundle_dir"], "manifest.json"), encoding="utf-8"))
        ok(v["ok"] and v["n_numeric_checks"] >= 4 and not v["mismatches"]
           and man["verification"]["status"] == "passed",
           f"EB1 standalone CEA bundle exports & passes isolated PYTHONPATH='' verification ({v['n_digest_checks']}+{v['n_numeric_checks']} checks)")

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

        # EB5: tamper detection runs BEFORE importing model_math.py / bundle_math.py, and re-export purges stale files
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

    # EB6: analysis.cost_outputs dict mapping + direct_seed verify offline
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

    # EB7: lifetime-YLL CEA (`deaths: lifetime` + `life_table` at r=3%) matches `cea.py` exactly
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

    # Helper for synthetic built-engine bundle tests (EB8..EB10)
    def _stage_built_bundle(bdir: str, eng_py: str, u_csv: str, state: dict) -> None:
        for sub in ("engine", "inputs", "parameters"):
            os.makedirs(os.path.join(bdir, sub), exist_ok=True)
        for src_rel, dst_rel in (
            ("toolkit/engines/contract.py", "engine/contract.py"),
            ("toolkit/engines/horizon.py", "engine/horizon.py"),
            ("toolkit/analysis/bundle_math.py", "bundle_math.py"),
        ):
            open(os.path.join(bdir, dst_rel), "wb").write(open(os.path.join(ROOT, src_rel), "rb").read())
        open(os.path.join(bdir, "engine", "engine.py"), "w", encoding="utf-8").write(eng_py)
        open(os.path.join(bdir, "inputs", "u.csv"), "w", encoding="utf-8").write(u_csv)
        open(os.path.join(bdir, "parameters", "frozen_state.json"), "w", encoding="utf-8").write(json.dumps(state))
        open(os.path.join(bdir, "model_math.py"), "w", encoding="utf-8").write(_model_math_source("engine"))
        open(os.path.join(bdir, "reproduce.py"), "w", encoding="utf-8").write(_reproduce_source())
        rels = (
            "bundle_math.py", "engine/contract.py", "engine/horizon.py", "engine/engine.py",
            "inputs/u.csv", "parameters/frozen_state.json", "model_math.py", "reproduce.py",
        )
        files = {rel: _sha256_bytes(open(os.path.join(bdir, rel), "rb").read()) for rel in rels}
        open(os.path.join(bdir, "manifest.json"), "w", encoding="utf-8").write(json.dumps({"files": files}))

    with tempfile.TemporaryDirectory() as td8:
        # EB8: built engine with convenience run(), stray print(), and partial age_shares obeys BE14 parity
        eng8 = (
            "from toolkit.engines.contract import EngineCard, Outcomes, ParamSpec\n"
            "class Model:\n"
            "    def describe(self):\n"
            "        return EngineCard(name='built:t8', version='1.0', mechanisms=['m'], components={},\n"
            "            unit_attributes={}, outputs={'per_capita': ['cases'], 'windows': [], 'cost_drivers': []},\n"
            "            age_groups=['g0', 'g1', 'g2'], valid_ranges={}, fitted={}, benchmarks=[], notes=[])\n"
            "    def parameters(self):\n"
            "        return [ParamSpec(name='r', value=0.1, kind='fixed', units='1')]\n"
            "    def evaluate(self, params, unit, package, horizon):\n"
            "        print('stray engine log line')\n"
            "        return Outcomes(per_capita={'cases': {'g0': 0.3, 'g1': 0.6, 'g2': 0.9}},\n"
            "            windows={}, cost_drivers={}, meta={'age_shares': {'g0': 0.9, 'g2': 0.1}})\n"
            "    def run(self, params, unit, package, horizon, seed=0):\n"
            "        return self.evaluate(params, unit, package, horizon)\n"
        )
        st8 = {
            "schema": "model_bundle_state/1", "evaluation": "direct",
            "engine": {"kind": "built", "build_kind": "closed_form", "module": "engine", "class_name": "Model", "config": {}},
            "theta0": {"r": 0.1}, "z0": {}, "direct_seed": 1,
            "calibration_method": "none", "calibration_attribute": None, "calibration_scale": "linear",
            "units_csv_rel": "u.csv", "uid_col": "id",
            "populations": {"all": {"age_groups": ["g0", "g1", "g2"], "column": "pop"}},
            "engine_attributes": {},
            "horizon": {"start": 2025.0, "stop": 2026.0, "window": [2025.0, 2026.0], "windows": {}, "delivery": None},
            "packages": {"none": {}}, "package_components": {"none": []},
            "cost_outputs": {}, "outcomes": ["cases"], "comparator": "none",
            "options": {"components": {}, "populations": {"total": "pop"}, "prices": {}, "cost_items": []},
            "cost_effectiveness": None, "life_table_rel": None, "expected_cea": None,
            "expected_point_comparator": {"cases": 180.0}, "burden_anchored": False,
        }
        _stage_built_bundle(td8, eng8, "id,pop\nu1,300\n", st8)
        v8 = verify_isolated(td8)
        ok(v8["ok"] and v8["n_numeric_checks"] == 1 and not v8["mismatches"],
           f"EB8 built engine with stray stdout & partial age_shares obeys BE14 parity ({v8.get('mismatches')})")

        # EB9: burden_anchored=True ACTUALLY verifies expected_point_comparator + YLL/YLD DALY recomposition
        td9 = os.path.join(td8, "eb9")
        eng9 = (
            "from toolkit.engines.contract import EngineCard, Outcomes, ParamSpec\n"
            "class Model:\n"
            "    def describe(self):\n"
            "        return EngineCard(name='built:eb9', version='0.1', mechanisms=['t'],\n"
            "            components={'c': [0, 1]}, unit_attributes={}, outputs={'per_capita': ['cases', 'deaths', 'dalys'], 'windows': [], 'cost_drivers': []},\n"
            "            age_groups=['g0', 'g1'], valid_ranges={})\n"
            "    def parameters(self):\n"
            "        return [ParamSpec('r', 0.1, 'fixed', '1', 0.0, 1.0, 't')]\n"
            "    def evaluate(self, params, unit, package, horizon):\n"
            "        return Outcomes(\n"
            "            per_capita={'cases': {'g0': 1.0, 'g1': 0.1}, 'deaths': {'g0': 0.01, 'g1': 0.002}, 'dalys': {'g0': 0.6, 'g1': 0.08}},\n"
            "            windows={}, cost_drivers={}, meta={'age_shares': {'g0': 0.1, 'g1': 0.9}},\n"
            "        )\n"
        )
        # g0 pop=100, g1 pop=900:
        # raw cases = 100*1.0 + 900*0.1 = 190 -> *0.8 = 152.0
        # raw deaths = 100*0.01 + 900*0.002 = 2.8 -> *2.0 = 5.6
        # raw YLL (w: g0=50, g1=30) = 100*0.5 + 900*0.06 = 50 + 54 = 104 -> *2.0 = 208
        # raw YLD = (100*0.6 - 50) + (900*0.08 - 54) = 10 + 18 = 28 -> *0.8 = 22.4
        # anchored dalys = 208 + 22.4 = 230.4
        st9 = dict(
            st8,
            populations={"all": {"age_groups": ["g0", "g1"], "column": "pop"}},
            outcomes=["cases", "deaths", "dalys"],
            yll_weights={"deaths": "deaths", "dalys": "dalys", "w": {"g0": 50.0, "g1": 30.0}},
            burden_anchored=True,
            burden_anchor={
                "unit_factors": {"u1": {"cases": 0.8, "deaths": 2.0}},
                "cost_scaling": {},
                "daly_comp": {"outcome": "dalys", "deaths": "deaths", "cases": "cases"},
                "daly_check": None,
            },
            expected_point_comparator={"cases": 152.0, "deaths": 5.6, "dalys": 230.4},
        )
        _stage_built_bundle(td9, eng9, "id,pop\nu1,1000\n", st9)
        v9 = verify_isolated(td9)
        ok(v9["ok"] and v9["n_numeric_checks"] == 3 and not v9["mismatches"],
           f"EB9 burden_anchored=True verifies anchored cases/deaths + composed DALYs ({v9.get('mismatches')})")

        # EB10: zero numeric checks on a direct bundle fails closed (no vacuous PASS on digests alone)
        td10 = os.path.join(td8, "eb10")
        st10 = dict(st8, expected_cea=None, expected_point_comparator=None)
        _stage_built_bundle(td10, eng8, "id,pop\nu1,300\n", st10)
        v10 = verify_isolated(td10)
        ok((not v10["ok"]) and v10.get("n_numeric_checks") == 0,
           f"EB10 direct bundle with zero numeric checks fails closed ({v10.get('mismatches')})")

        # EB11: registered engine AST closure bundles sibling modules & imports cleanly offline (PYTHONPATH="")
        comp_eng = os.path.join(ROOT, "toolkit", "engines", "compartmental", "engine.py")
        if os.path.isfile(comp_eng):
            cfiles, cdotted = _collect_registered_engine_closure(comp_eng)
            ok("compartmental/engine.py" in cfiles and cdotted == "compartmental.engine",
               f"EB11 registered engine AST closure resolves package path ({cdotted}, {len(cfiles)} files)")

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
