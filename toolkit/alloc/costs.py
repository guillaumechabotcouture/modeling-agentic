#!/usr/bin/env python3
"""Toolkit, "budget allocation across units" template: costs (T1).

    python3 toolkit/alloc/costs.py <spec.yaml> [--units <csv>] [--json]
    python3 toolkit/alloc/costs.py --self-test

E7 attempt 7's `models/costs.py` was the most finding-dense file of the run:
- the SMC drug counted twice beside an all-in cost (R-024);
- case-management cost charged on a population the effect did not reach
  (R-026, D-021, R-031);
- service costs left in mixed price years (R-039, D-030).
Each run rewrote this. Here the costs are declared in the question spec, and
those error classes fail validation before any number is computed.

Spec (the `units`, `components`, `packages`, `prices` and `cost_items`
sections of the template spec):

    units:
      csv: data/units.csv
      id: lga_id
      populations: {total: pop_2024, u5: pop_u5_2024, smc_eligible: pop_smc_3_59m}
    components:
      net_dual_ai: {group: net}          # at most one component per group in a package
      smc: {eligible: smc_eligible}       # the population the component reaches
      cm_u5: {eligible: u5, reach_share: 0.54}
    packages:                             # explicit, or {generate: true} for every combination
      none: []
      dual: [net_dual_ai]
    prices:
      base_year: 2024
      index_name: US CPI-U annual average
      index: {2015: 237.0, 2021: 271.0, 2024: 313.7}
      local:                              # for price_rule local_index (Turner et al. 2019, method 3)
        currency: NGN
        exchange_rate: {2021: 401.2, 2024: 1479.0}   # local currency per USD
        index: {2021: 354.3, 2024: 699.4}            # local consumer price index
    cost_items:
      - id: smc_all_in
        component: smc
        value: 0.94
        price_year: 2021
        price_rule: index                 # index: base-currency index; local_index: through the local currency
                                          # (source-year rate, local inflation, base-year rate); as_published
        basis: per_eligible               # per_person | per_eligible | per_reached | per_commodity | per_unit
                                          # | per_outcome (a model output: outcome: <name>, incremental:
                                          #   true for the package minus the package without this component)
                                          # per_unit (F6 S1-3; `fixed` is the older name): a fixed amount per
                                          #   unit whose package has the component (setup, supervision,
                                          #   capacity), whatever its population
        times: 4                          # e.g. cycles per year
        years: 3                          # charged per year over the window (default 1: once)
        share: 1.0                        # share of the basis population charged (e.g. sprayed structures)
        includes: [drug, delivery]        # what the value covers: two items of one component may not overlap
        not_double_counted:               # optional: why an overlap with another item of the component is
          other_item_id: "<reason>"       #   not a double count (a reason of at least 10 characters)
        people_per_commodity: 1.8         # per_commodity only

Floored increments: an incremental per_outcome cost is floored at zero when the
package has less of the outcome than the package without the component (prevention
in the package removes cases). `cost_matrix(..., floors=[])` records each one and
`floor_report()` counts them as units x packages, with a statement that they are
floors, not costs or savings.

Validation (fail closed, before computing):
- unknown components and missing population fields;
- an index price rule without index entries for its price year and the base year;
- two items of one component whose `includes` overlap (a double count), unless
  one of them states why under `not_double_counted: {<other id>: <reason>}`;
- a per_unit item charged on a population (it is charged once per unit);
- for a targeted component (one with an eligible population), any
  population-based cost charged on another population, whatever its basis,
  unless the item gives `charged_beyond_eligible: <reason>`; so a targeted
  intervention cannot be costed on everyone;
- a packaged component with no cost item, unless it declares
  `cost_free: <reason>`;
- a package with two components of one group.
"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
import os
import sys
import tempfile

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

BASES = ("per_person", "per_eligible", "per_reached", "per_commodity", "per_unit", "fixed", "per_outcome")
PER_UNIT = ("per_unit", "fixed")     # F6 S1-3: a fixed amount per unit receiving the component (`fixed`: older name)
MIN_REASON = 10


def _reason_ok(w) -> bool:
    """A stated reason: a string with at least MIN_REASON non-whitespace characters (Codex S1-3 P2)."""
    return isinstance(w, str) and len("".join(w.split())) >= MIN_REASON
RULES = ("index", "local_index", "as_published")


def _num(x):
    return float(x) if isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) else None


def packages(spec: dict) -> dict[str, frozenset]:
    """Package name -> its components (explicit, or every combination with at most one per group)."""
    comps = spec.get("components") or {}
    p = spec.get("packages") or {}
    if isinstance(p, dict) and p.get("generate") is True:
        groups: dict[str, list] = {}
        for c, d in comps.items():
            groups.setdefault(str((d or {}).get("group") or c), []).append(c)
        out = {}
        for pick in itertools.product(*[[None] + sorted(v) for _k, v in sorted(groups.items())]):
            cs = frozenset(c for c in pick if c)
            out["+".join(sorted(cs)) or "none"] = cs
        return out
    return {str(k): frozenset(str(c) for c in (v or [])) for k, v in (p or {}).items()}


def validate(spec: dict, unit_fields: set[str] | None = None) -> list[str]:
    errs = []
    comps = spec.get("components")
    if not isinstance(comps, dict) or not comps:
        return ["components: a mapping of every intervention component is required"]
    pops = ((spec.get("units") or {}).get("populations") or {})
    if not isinstance(pops, dict) or "total" not in pops:
        errs.append("units.populations: map population names to unit columns, including `total`")
        pops = {}
    if unit_fields is not None:
        errs += [f"units.populations.{k}: column {v} is not in the units table" for k, v in pops.items()
                 if v not in unit_fields]
    for c, d in comps.items():
        d = d or {}
        if d.get("eligible") and d["eligible"] not in pops:
            errs.append(f"components.{c}: eligible population {d['eligible']} is not in units.populations")
        if d.get("reach_share") is not None and not (_num(d["reach_share"]) is not None and 0 < d["reach_share"] <= 1):
            errs.append(f"components.{c}: reach_share must be in (0, 1]")
    pk = packages(spec)
    if not pk:
        errs.append("packages: at least one package is required")
    for name, cs in pk.items():
        unknown = sorted(cs - set(comps))
        if unknown:
            errs.append(f"packages.{name}: unknown components {', '.join(unknown)}")
        grp = [str((comps.get(c) or {}).get("group") or c) for c in cs]
        dup = sorted({g for g in grp if grp.count(g) > 1})
        if dup:
            errs.append(f"packages.{name}: more than one component of group {', '.join(dup)}")
    pr = spec.get("prices") or {}
    base, idx = pr.get("base_year"), {str(k): v for k, v in (pr.get("index") or {}).items()}
    items = spec.get("cost_items")
    if not isinstance(items, list) or not items:
        return errs + ["cost_items: a non-empty list is required"]
    seen, by_comp = set(), {}
    for it in items:
        if not isinstance(it, dict):
            errs.append("cost_items: an entry is not a mapping")
            continue
        iid, c = str(it.get("id") or "?"), str(it.get("component") or "")
        if iid in seen:
            errs.append(f"cost_items.{iid}: duplicate id")
        seen.add(iid)
        if c not in comps:
            errs.append(f"cost_items.{iid}: unknown component {c or '(none)'}")
            continue
        by_comp.setdefault(c, []).append(it)
        if _num(it.get("value")) is None or it["value"] < 0:
            errs.append(f"cost_items.{iid}: value must be a non-negative number")
        basis, rule = it.get("basis"), it.get("price_rule")
        if basis not in BASES:
            errs.append(f"cost_items.{iid}: basis must be one of {', '.join(BASES)}")
        if rule not in RULES:
            errs.append(f"cost_items.{iid}: price_rule must be one of {', '.join(RULES)}")
        if rule == "index":
            py = str(it.get("price_year"))
            if py not in idx or str(base) not in idx:
                errs.append(f"cost_items.{iid}: price_rule index needs prices.index entries for its price year "
                            f"{py} and the base year {base}")
        elif rule == "local_index":
            py, loc = str(it.get("price_year")), (pr.get("local") or {})
            xr = {str(k): v for k, v in (loc.get("exchange_rate") or {}).items()}
            li = {str(k): v for k, v in (loc.get("index") or {}).items()}
            miss = [f"{n} {y}" for n, t in (("exchange_rate", xr), ("index", li)) for y in (py, str(base)) if y not in t]
            if miss:
                errs.append(f"cost_items.{iid}: price_rule local_index needs prices.local entries: {', '.join(miss)}")
        elif it.get("price_year") is None:
            errs.append(f"cost_items.{iid}: price_year is required (as published: the year the price is quoted for)")
        cd = comps[c] or {}
        if basis in ("per_eligible", "per_reached"):
            if not cd.get("eligible"):
                errs.append(f"cost_items.{iid}: {basis} needs components.{c}.eligible")
            elif it.get("population") not in (None, cd["eligible"]):
                errs.append(f"cost_items.{iid}: charged on {it['population']}, but {c} reaches {cd['eligible']}: "
                            "cost and benefit must be on the same population")
        if basis == "per_reached" and cd.get("reach_share") is None:
            errs.append(f"cost_items.{iid}: per_reached needs components.{c}.reach_share")
        if basis in ("per_person", "per_commodity") and it.get("population", "total") not in pops:
            errs.append(f"cost_items.{iid}: population {it.get('population')} is not in units.populations")
        if (basis in ("per_person", "per_commodity") and cd.get("eligible")
                and it.get("population", "total") != cd["eligible"]
                and len(str(it.get("charged_beyond_eligible") or "").strip()) < 10):
            errs.append(f"cost_items.{iid}: {c} reaches {cd['eligible']} but this {basis} cost is charged on "
                        f"{it.get('population', 'total')}; charge it on {cd['eligible']}, or give "
                        "`charged_beyond_eligible: <reason>` for a cost that genuinely covers more people "
                        "(e.g. community-wide mobilisation)")
        if basis == "per_outcome":
            if not str(it.get("outcome") or "").strip():
                errs.append(f"cost_items.{iid}: per_outcome needs `outcome: <model output name>`")
            if it.get("population") is not None:
                errs.append(f"cost_items.{iid}: per_outcome is charged on a model output, not a population")
            if it.get("incremental") and pk:
                from toolkit.analysis.bundle_math import resolve_incremental_base
                for pname, cs in pk.items():
                    if c in cs:
                        try:
                            resolve_incremental_base(pname, c, pk)
                        except ValueError as exc:
                            errs.append(
                                f"cost_items.{iid}: incremental per_outcome item {exc} "
                                f"(add a unique package equal to {pname} without {c} to options.packages)"
                            )
        if basis in PER_UNIT and it.get("population") is not None:
            errs.append(f"cost_items.{iid}: {basis} is charged once per unit receiving {c}, not on a population; "
                        "drop `population`, or use per_person")
        if basis == "per_commodity" and not (_num(it.get("people_per_commodity")) or 0) > 0:
            errs.append(f"cost_items.{iid}: per_commodity needs people_per_commodity > 0")
        for k in ("times", "years", "share"):
            if it.get(k) is not None and not (_num(it[k]) is not None and it[k] > 0):
                errs.append(f"cost_items.{iid}: {k} must be > 0")
        if not isinstance(it.get("includes"), list) or not it["includes"]:
            errs.append(f"cost_items.{iid}: includes must list what the value covers (e.g. [drug, delivery])")
    for c, its in by_comp.items():
        overlaps = set()
        for a, b in itertools.combinations(its, 2):
            both = sorted(set(map(str, a.get("includes") or [])) & set(map(str, b.get("includes") or [])))
            if not both:
                continue
            ia, ib = str(a.get("id")), str(b.get("id"))
            overlaps |= {(ia, ib), (ib, ia)}
            why = [x["not_double_counted"].get(o) for x, o in ((a, ib), (b, ia))
                   if isinstance(x.get("not_double_counted"), dict)]
            if not any(_reason_ok(w) for w in why):
                errs.append(f"cost_items.{ia} and {ib} both include {', '.join(both)} for {c}: a double count; "
                            f"remove the part from one item, or state under `not_double_counted: {{{ib}: <reason>}}` "
                            f"in {ia} why the two prices do not cover the same thing")
        for it in its:
            ndc = it.get("not_double_counted")
            if ndc is None:
                continue
            if not isinstance(ndc, dict):
                errs.append(f"cost_items.{it.get('id')}: not_double_counted must map another item's id to a reason")
                continue
            for o, w in ndc.items():
                if (str(it.get("id")), str(o)) not in overlaps:
                    errs.append(f"cost_items.{it.get('id')}: not_double_counted names {o}, which is not an item of {c} "
                                "whose includes overlap this one's")
                elif not _reason_ok(w):
                    errs.append(f"cost_items.{it.get('id')}: not_double_counted.{o} needs a reason: text of at least "
                                f"{MIN_REASON} characters other than spaces")
    used = set().union(*pk.values()) if pk else set()
    for c in sorted(used - set(by_comp)):
        if not str((comps.get(c) or {}).get("cost_free") or "").strip():
            errs.append(f"components.{c}: no cost item; give one, or `cost_free: <reason>`")
    return errs


def _factor(it: dict, prices: dict) -> float:
    from toolkit.analysis.bundle_math import price_factor
    return price_factor(it, prices)


def item_cost(it: dict, unit: dict, spec: dict, package: str | None = None, outcome=None, pk=None,
              floors: list | None = None, *, floor: bool = True) -> float:
    """One item's cost for one unit over the window, in base-year prices. A per_outcome item
    needs the package and `outcome(unit, package) -> {name: value}` (the run's model). When
    `floor=True` (the budget/allocation default), an incremental increment below zero is floored
    at zero and recorded in `floors`; when `floor=False` (cost-effectiveness offsets), negative
    increments are preserved as savings."""
    comps, pops = spec["components"], spec["units"]["populations"]
    cd = comps[it["component"]] or {}
    basis = it["basis"]
    if basis == "per_outcome":
        if outcome is None or package is None:
            raise ValueError(f"cost item {it['id']} is per_outcome: cost_matrix needs outcome=")
        pk = pk or packages(spec)
        v = _num(outcome(unit, package).get(it["outcome"]))
        if v is None:
            raise ValueError(f"outcome {it['outcome']} for unit {unit.get(spec['units']['id'])}, package {package} "
                             "is not a number")
        if it.get("incremental"):
            from toolkit.analysis.bundle_math import resolve_incremental_base
            try:
                base = resolve_incremental_base(package, it["component"], pk)
            except ValueError as exc:
                raise ValueError(f"cost item {it['id']}: {exc}") from exc
            b = _num(outcome(unit, base).get(it["outcome"]))
            if b is None:
                raise ValueError(f"outcome {it['outcome']} for package {base} is not a number")
            if floor:
                if v - b < 0 and floors is not None:
                    floors.append({"unit": str(unit.get(spec["units"]["id"])), "package": package, "item": it["id"],
                                   "increment": v - b})
                v = max(v - b, 0.0)
            else:
                v = v - b
        q = v
    elif basis in PER_UNIT:
        q = 1.0
    else:
        pop_name = cd["eligible"] if basis in ("per_eligible", "per_reached") else it.get("population", "total")
        q = float(unit[pops[pop_name]])
        if basis == "per_reached":
            q *= float(cd["reach_share"])
        if basis == "per_commodity":
            q /= float(it["people_per_commodity"])
    return (float(it["value"]) * _factor(it, spec.get("prices") or {}) * q * float(it.get("share", 1.0))
            * float(it.get("times", 1.0)) * float(it.get("years", 1.0)))


def cost_matrix(spec: dict, units: list[dict], outcome=None, floors: list | None = None,
                *, floor: bool = True) -> dict:
    """{unit_id: {package: {"total": $, "items": {item_id: $}}}} in base-year prices.
    `outcome(unit_row, package) -> {name: value}` supplies model outputs for per_outcome items;
    `floors`, a list, receives each incremental per_outcome cost floored at zero when `floor=True`."""
    errs = validate(spec, set(units[0]) if units else None)
    if errs:
        raise ValueError("invalid cost spec: " + "; ".join(errs))
    if outcome is None and any(it.get("basis") == "per_outcome" for it in spec["cost_items"]):
        raise ValueError("the spec has per_outcome cost items: pass outcome=<function of (unit, package)>")
    uid = spec["units"]["id"]
    pk = packages(spec)
    fixed_items = [it for it in spec["cost_items"] if it["basis"] != "per_outcome"]
    out_items = [it for it in spec["cost_items"] if it["basis"] == "per_outcome"]
    memo: dict = {}

    def cached(u, p):
        key = (str(u[uid]), p)
        if key not in memo:
            memo[key] = outcome(u, p)
        return memo[key]
    out = {}
    for u in units:
        per_item = {it["id"]: item_cost(it, u, spec) for it in fixed_items}
        row = {}
        for name, cs in pk.items():
            items = {it["id"]: v for it in fixed_items for i_, v in [(it["id"], per_item[it["id"]])]
                     if it["component"] in cs}
            for it in out_items:
                if it["component"] in cs:
                    items[it["id"]] = item_cost(it, u, spec, name, cached, pk, floors, floor=floor)
            row[name] = {"total": sum(items.values()), "items": items}
        out[str(u[uid])] = row
    return out


def floor_report(floors: list, spec: dict | None = None) -> dict:
    """Floored per-outcome increments as units x packages (F6 S1-3), with a statement for readers. `items`: the
    spec's incremental per_outcome items (the ones a floor can apply to)."""
    items = sorted(str(it["id"]) for it in (spec or {}).get("cost_items") or []
                   if it.get("basis") == "per_outcome" and it.get("incremental"))
    pairs = {(f["unit"], f["package"]) for f in floors}
    by_item: dict = {}
    for f in floors:
        by_item.setdefault(f["item"], set()).add((f["unit"], f["package"]))
    n = len(pairs)
    return {"items": items, "n_unit_packages": n, "by_item": {k: len(v) for k, v in sorted(by_item.items())},
            # number-free, so results.md can carry it beside the count's claim
            "statement": ("In each of these combinations the package has less of the outcome than the same package "
                          "without the component, so the increment is below zero and is charged as nothing. These "
                          "are floors, not a cost or a saving." if n else
                          "No per-outcome cost increment was floored at zero here.")}


def draw_floor_summary(per_draw: list) -> dict:
    """The floors of every uncertainty draw (F6 S1-3, Codex P2): `per_draw` is each draw's floor records. Published
    beside the point's, so a point without floors never reads as none anywhere."""
    counts = [len({(f["unit"], f["package"]) for f in fl}) for fl in per_draw]
    k = sum(c > 0 for c in counts)
    return {"draws": len(counts), "draws_with_floors": k, "max_unit_packages": max(counts, default=0),
            "per_draw": counts,
            "statement": ("In the draws with floors, a per-outcome cost increment below zero is charged as nothing; "
                          "these are floors, not a cost or a saving, and they enter the draws' costs and "
                          "affordability as zeros." if k else "No uncertainty draw floored a per-outcome cost "
                          "increment at zero.")}


def load_units(spec: dict, base_dir: str, csv_path: str | None = None) -> list[dict]:
    with open(csv_path or os.path.join(base_dir, spec["units"]["csv"]), newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


# --------------------------------------------------------------------------- self-test

def _planted() -> tuple[dict, list[dict]]:
    """A synthetic world with known costs and planted traps (design doc §3.5, planted-truth test)."""
    units = [{"id": f"u{i}", "pop": 10000 + 1000 * i, "elig": (2000 + 100 * i) if i % 2 == 0 else 0} for i in range(40)]
    spec = {
        "units": {"id": "id", "populations": {"total": "pop", "eligible": "elig"}},
        "components": {"c1": {}, "c2": {"eligible": "eligible"}},
        "packages": {"generate": True},
        "prices": {"base_year": 2024, "index": {"2015": 237.0, "2024": 313.7}},
        "cost_items": [
            {"id": "c1_delivered", "component": "c1", "value": 2.0, "price_year": 2015, "price_rule": "index",
             "basis": "per_commodity", "people_per_commodity": 2.0, "includes": ["commodity", "delivery"]},
            {"id": "c2_all_in", "component": "c2", "value": 1.0, "price_year": 2024, "price_rule": "index",
             "basis": "per_eligible", "times": 4, "includes": ["drug", "delivery"]},
        ]}
    return spec, units


def _self_test() -> int:
    fails = []

    def ok(c, m):
        if not c:
            fails.append(m)

    spec, units = _planted()
    ok(validate(spec, set(units[0])) == [], f"TC1 the planted spec is valid: {validate(spec, set(units[0]))}")
    ok(set(packages(spec)) == {"none", "c1", "c2", "c1+c2"}, f"TC2 generated packages: {sorted(packages(spec))}")
    m = cost_matrix(spec, units)
    f15 = 313.7 / 237.0
    ok(abs(m["u0"]["c1"]["total"] - 2.0 * f15 * 10000 / 2.0) < 1e-6,
       f"TC3 a 2015 price converted with the index, per commodity: {m['u0']['c1']}")
    ok(abs(m["u0"]["c2"]["total"] - 1.0 * 2000 * 4) < 1e-6 and m["u1"]["c2"]["total"] == 0.0,
       f"TC4 a targeted component costed on its eligible population only: {m['u0']['c2']} {m['u1']['c2']}")
    ok(abs(m["u0"]["c1+c2"]["total"] - (m["u0"]["c1"]["total"] + m["u0"]["c2"]["total"])) < 1e-9
       and m["u0"]["none"]["total"] == 0.0, "TC5 a bundle costs the sum of its components; none costs nothing")
    total = sum(m[u["id"]]["c1+c2"]["total"] for u in units)
    want = sum(2.0 * f15 * u["pop"] / 2.0 + 4.0 * u["elig"] for u in units)
    ok(abs(total - want) < 1e-6, f"TC6 the planted total is recovered exactly: {total} vs {want}")
    # The planted traps, each must fail validation.
    dup = {**spec, "cost_items": spec["cost_items"] + [
        {"id": "c2_drug", "component": "c2", "value": 0.26, "price_year": 2024, "price_rule": "as_published",
         "basis": "per_eligible", "times": 4, "includes": ["drug"]}]}
    ok(any("double count" in e for e in validate(dup)), "TC7 a drug line beside an all-in cost is a double count (R-024)")
    wrong_pop = {**spec, "cost_items": [spec["cost_items"][0], {**spec["cost_items"][1], "population": "total"}]}
    ok(any("same population" in e for e in validate(wrong_pop)),
       "TC8 a targeted component charged on everyone fails (R-026 / D-021)")
    no_idx = {**spec, "cost_items": [{**spec["cost_items"][0], "price_year": 2019}, spec["cost_items"][1]]}
    ok(any("price year 2019" in e for e in validate(no_idx)), "TC9 a price year with no index entry fails (R-039)")
    free = {**spec, "cost_items": [spec["cost_items"][0]]}
    ok(any("components.c2: no cost item" in e for e in validate(free)), "TC10 an allocated component with no cost fails")
    ok(validate({**free, "components": {"c1": {}, "c2": {"eligible": "eligible", "cost_free": "donated"}}}) == [],
       "TC11 ... unless it is declared cost-free with a reason")
    for b in ("per_person", "per_commodity"):
        sneaky = {**spec, "cost_items": [spec["cost_items"][0],
                                         {**spec["cost_items"][1], "basis": b, "people_per_commodity": 1.0}]}
        ok(any("is charged on total" in e for e in validate(sneaky)),
           f"TC19 (Codex) a targeted component's {b} cost on the whole population fails")
        ok(validate({**sneaky, "cost_items": [sneaky["cost_items"][0],
                                              {**sneaky["cost_items"][1],
                                               "charged_beyond_eligible": "community mobilisation for everyone"}]}) == [],
           f"TC20 ... unless it says why the cost covers more people ({b})")
    reach = {**spec, "cost_items": [spec["cost_items"][0], {**spec["cost_items"][1], "basis": "per_reached"}]}
    ok(any("reach_share" in e for e in validate(reach)), "TC12 per_reached needs the component's reach share")
    reach["components"] = {"c1": {}, "c2": {"eligible": "eligible", "reach_share": 0.5}}
    ok(abs(cost_matrix(reach, units)["u0"]["c2"]["total"] - 0.5 * 2000 * 4) < 1e-6,
       "TC13 per_reached charges only the reached share")
    grp = {**spec, "components": {"c1": {"group": "net"}, "c1b": {"group": "net"}, "c2": {"eligible": "eligible"}},
           "packages": {"bad": ["c1", "c1b"]}}
    ok(any("more than one component of group net" in e for e in validate(grp)), "TC14 one component per group")
    ok("bad" not in packages({**grp, "packages": {"generate": True}}), "TC15 generated packages respect groups")
    ok(any("column elig" in e for e in validate(spec, {"id", "pop"})), "TC16 a population column missing from the units fails")
    # per_outcome: a cost per extra case treated because of the component (a model output).
    po = {**spec, "cost_items": spec["cost_items"] + [
        {"id": "c2_per_case", "component": "c2", "value": 5.0, "price_year": 2024, "price_rule": "index",
         "basis": "per_outcome", "outcome": "treated", "incremental": True, "includes": ["case_management"]}]}
    treated = lambda u, p: {"treated": 100.0 + (30.0 if "c2" in packages(po)[p] else 0.0)  # noqa: E731
                            + (10.0 if "c1" in packages(po)[p] else 0.0)}
    ok(validate(po) == [], f"TC21 a per_outcome item is valid: {validate(po)}")
    mo = cost_matrix(po, units, outcome=treated)
    ok(abs(mo["u0"]["c2"]["items"]["c2_per_case"] - 5.0 * 30) < 1e-9
       and abs(mo["u0"]["c1+c2"]["items"]["c2_per_case"] - 5.0 * 30) < 1e-9 and "c2_per_case" not in mo["u0"]["c1"]["items"],
       f"TC22 an incremental per_outcome cost charges only the extra cases its component causes: {mo['u0']}")
    try:
        cost_matrix(po, units)
        ok(False, "TC23 a per_outcome spec without an outcome function must refuse")
    except ValueError as e:
        ok("outcome=" in str(e), f"TC23 per_outcome needs outcome=: {e}")
    ok(any("needs `outcome" in e for e in validate({**po, "cost_items": po["cost_items"][:-1] + [
        {**po["cost_items"][-1], "outcome": ""}]})), "TC24 per_outcome names its output")
    loc = {**spec, "prices": {**spec["prices"], "local": {"currency": "NGN", "exchange_rate": {"2021": 401.2, "2024": 1479.0},
                                                       "index": {"2021": 354.3, "2024": 699.4}}},
           "cost_items": [spec["cost_items"][0], {**spec["cost_items"][1], "price_year": 2021, "price_rule": "local_index"}]}
    f3 = 401.2 / 1479.0 * 699.4 / 354.3      # E7 attempt 7's Turner method-3 factor for 2021, 0.535
    ok(validate(loc) == [] and abs(cost_matrix(loc, units)["u0"]["c2"]["total"] - f3 * 2000 * 4) < 1e-6,
       f"TC17 local_index converts through the local currency (Turner method 3): {validate(loc)}")
    ok(any("prices.local entries" in e for e in validate({**loc, "prices": spec["prices"]})),
       "TC18 local_index without local rates and index fails")
    _self_test_structure(ok, spec, units, po, treated)
    if fails:
        print("SELF-TEST FAILURES:")
        for f in fails:
            print("  -", f)
        return 1
    print("OK: all self-test cases passed.")
    return 0


def _self_test_structure(ok, spec, units, po, treated) -> None:
    """F6 S1-3: a fixed cost per unit receiving a component, what each price includes, and floored increments."""
    pu = {**spec, "cost_items": spec["cost_items"] + [
        {"id": "c2_setup", "component": "c2", "value": 500.0, "price_year": 2024, "price_rule": "as_published",
         "basis": "per_unit", "years": 3, "includes": ["supervision", "setup"]}]}
    ok(validate(pu) == [], f"TC25 a per_unit cost item is valid: {validate(pu)}")
    try:
        m = cost_matrix(pu, units)
        ok(m["u0"]["c2"]["items"].get("c2_setup") == 1500.0 and m["u3"]["c1+c2"]["items"].get("c2_setup") == 1500.0
           and "c2_setup" not in m["u0"]["c1"]["items"] and m["u0"]["none"]["total"] == 0.0,
           f"TC26 per_unit charges value x years once per unit receiving the component, whatever its population: {m['u0']}")
    except Exception as e:   # noqa: BLE001
        ok(False, f"TC26 per_unit is costed: {e!r}")
    ok(any("per_unit" in e and "population" in e for e in validate(
        {**pu, "cost_items": pu["cost_items"][:-1] + [{**pu["cost_items"][-1], "population": "total"}]})),
       "TC27 a per_unit item charged on a population is refused (it is charged once per unit)")
    # The hand calculation: 3 units, pick one of none / t / p per unit. t costs $1,000 and averts 100 everywhere; p
    # costs $2,000 and averts 150, 140, 130. Budget $3,000. Without a fixed part the optimum is t in all three
    # (300 averted, $3,000; p + t is 250). With a per-unit fixed cost of $1,500 for t, t costs $2,500 a unit, so
    # nothing pairs within $3,000 and the best single option is p in u0 (150 averted, $2,000).
    try:
        from toolkit.alloc import optimize as opt, packages as pkm
    except ImportError:
        import optimize as opt   # noqa: E402  (run as a script from toolkit/alloc)
        import packages as pkm   # noqa: E402
    hu = [{"id": f"h{i}", "pop": 1000, "elig": 1000} for i in range(3)]
    hs = {"units": {"id": "id", "populations": {"total": "pop", "eligible": "elig"}},
          "components": {"t": {}, "p": {"eligible": "eligible"}}, "packages": {"none": [], "t": ["t"], "p": ["p"]},
          "prices": {"base_year": 2024, "index": {"2024": 1.0}},
          "cost_items": [{"id": "t_drug", "component": "t", "value": 1.0, "price_year": 2024, "price_rule": "index",
                          "basis": "per_person", "includes": ["treatment"]},
                         {"id": "p_all_in", "component": "p", "value": 2.0, "price_year": 2024, "price_rule": "index",
                          "basis": "per_eligible", "includes": ["drug", "delivery"]}]}
    hb = {f"h{i}": {"none": 0.0, "t": 100.0, "p": 150.0 - 10 * i} for i in range(3)}

    def plan(s):
        cm = cost_matrix(s, hu)
        r = opt.solve(hb, {u: {p: v["total"] for p, v in ps.items()} for u, ps in cm.items()},
                      pkm.feasibility(s, hu), 3000.0, method="ilp")
        return r["choice"], r["objective"]
    c0, o0 = plan(hs)
    ok(c0 == {"h0": "t", "h1": "t", "h2": "t"} and abs(o0 - 300.0) < 1e-9, f"TC28 without a fixed part: t everywhere, 300 ({c0}, {o0})")
    try:
        c1, o1 = plan({**hs, "cost_items": hs["cost_items"] + [
            {"id": "t_capacity", "component": "t", "value": 1500.0, "price_year": 2024, "price_rule": "index",
             "basis": "per_unit", "includes": ["supervision", "capacity"]}]})
        ok(c1 == {"h0": "p", "h1": "none", "h2": "none"} and abs(o1 - 150.0) < 1e-9,
           f"TC29 a $1,500 fixed part per unit for t moves the plan to p in h0 alone, 150, as computed by hand ({c1}, {o1})")
    except Exception as e:   # noqa: BLE001
        ok(False, f"TC29 a per-unit fixed part changes the plan as computed by hand: {e!r}")
    # what each price includes: a per-outcome item and a per-unit item that both list a programme are refused
    ov = {**po, "cost_items": po["cost_items"][:-1] + [
        {**po["cost_items"][-1], "includes": ["treatment", "programme"]},
        {"id": "c2_programme", "component": "c2", "value": 900.0, "price_year": 2024, "price_rule": "index",
         "basis": "per_unit", "includes": ["programme", "supervision"]}]}
    ev = validate(ov)
    ok(any("c2_per_case and c2_programme both include programme" in e and "not_double_counted" in e for e in ev),
       f"TC30 a per-outcome and a per-unit item listing the same part are refused, and the remedy is named: {ev}")
    why = {**ov, "cost_items": ov["cost_items"][:-1] + [
        {**ov["cost_items"][-1], "not_double_counted": {"c2_per_case": "the per-case price covers only staff time "
                                                        "per case; this item is the fixed programme overhead"}}]}
    ok(validate(why) == [], f"TC31 ... unless the spec states why they do not double count: {validate(why)}")
    for bad, label in (({"c2_per_case": "short"}, "a reason under 10 characters"),
                       ({"c1_delivered": "covers a different component entirely"}, "a reason naming an item it "
                                                                                    "does not overlap"),
                       ({"c2_per_case": 1234567890}, "a number as the reason (Codex S1-3 P2)"),
                       ({"c2_per_case": ["1234567890"]}, "a list as the reason"),
                       ({"c2_per_case": {"x": "1234567890"}}, "a mapping as the reason"),
                       ({"c2_per_case": "a b c d e f g h i"}, "a reason under 10 non-whitespace characters")):
        b2 = {**ov, "cost_items": ov["cost_items"][:-1] + [{**ov["cost_items"][-1], "not_double_counted": bad}]}
        ok(any("not_double_counted" in e for e in validate(b2)), f"TC32 {label} is refused")
    # floored increments: c2 adds 30 treated cases alone, but with c1 the package has fewer cases than c1 alone
    # (prevention removes them), so the increment is floored at zero in every unit's c1+c2 package
    neg = lambda u, p: {"treated": 100.0 + (30.0 if "c2" in packages(po)[p] else 0.0)  # noqa: E731
                        - (50.0 if packages(po)[p] == {"c1", "c2"} else 0.0)}
    try:
        fl: list = []
        mf = cost_matrix(po, units, outcome=neg, floors=fl)
        rep = floor_report(fl)
        ok(mf["u0"]["c1+c2"]["items"]["c2_per_case"] == 0.0 and rep.get("n_unit_packages") == len(units)
           and rep.get("by_item") == {"c2_per_case": len(units)} and "not a cost" in rep.get("statement", ""),
           f"TC33 floored per-outcome increments are counted as units x packages, with a statement: {rep}")
        fl2: list = []
        cost_matrix(po, units, outcome=treated, floors=fl2)
        ok(floor_report(fl2).get("n_unit_packages") == 0, "TC34 no floor applied: a count of zero")
        fl3: list = []
        munf = cost_matrix(po, units, outcome=neg, floors=fl3, floor=False)
        ok(munf["u0"]["c1+c2"]["items"]["c2_per_case"] < 0.0 and fl3 == [],
           f"TC35 floor=False preserves negative incremental savings for cost-effectiveness ({munf['u0']['c1+c2']['items']['c2_per_case']})")
        po_miss = dict(po, packages={"none": [], "c1+c2": ["c1", "c2"]})
        errs_miss = validate(po_miss)
        ok(any("without c2" in e for e in errs_miss),
           f"TC36 incremental per_outcome missing package-without-component caught at spec validate ({errs_miss})")
        po_noprice = {k: v for k, v in po.items() if k != "prices"}
        po_noprice["cost_items"] = [dict(it, price_rule="as_published") for it in po["cost_items"]]
        m_np = cost_matrix(po_noprice, units, outcome=treated)
        ok(m_np["u0"]["c1+c2"]["total"] > 0,
           f"TC37 cost_matrix succeeds when prices block is omitted and items use price_rule=as_published ({m_np['u0']['c1+c2']['total']})")
    except Exception as e:   # noqa: BLE001
        ok(False, f"TC33 floored increments are reported: {e!r}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("spec", nargs="?")
    ap.add_argument("--units")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--self-test", action="store_true")
    a = ap.parse_args(argv)
    if a.self_test:
        return _self_test()
    if not a.spec:
        ap.error("spec required")
    spec = yaml.safe_load(open(a.spec))
    units = load_units(spec, os.path.dirname(os.path.abspath(a.spec)), a.units)
    errs = validate(spec, set(units[0]) if units else None)
    if errs:
        print("\n".join("ERROR: " + e for e in errs))
        return 1
    m = cost_matrix(spec, units)
    if a.json:
        print(json.dumps(m, indent=1))
    else:
        tot = {p: sum(m[u][p]["total"] for u in m) for p in packages(spec)}
        for p, v in sorted(tot.items(), key=lambda kv: kv[1]):
            print(f"{p}: {v:,.0f} (all units)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
