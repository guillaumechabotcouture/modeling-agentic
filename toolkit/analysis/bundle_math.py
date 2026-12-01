#!/usr/bin/env python3
"""Stdlib-only single-source-of-truth math primitives shared by live analysis and offline `model_bundle/`.

    python3 toolkit/analysis/bundle_math.py --self-test

Design invariants:
- Pure Python stdlib ONLY (zero harness, numpy, scipy, or YAML imports).
- Copied byte-for-byte into `<run_dir>/model_bundle/bundle_math.py` by `toolkit/analysis/export_bundle.py`
  and bind-mounted read-only into `/harness/toolkit/analysis/bundle_math.py` inside `bwrap` sandboxes.
- Never names any disease, country, or intervention (`added_domain_terms == []`).
- Zero file writes (`write_audit` clean) and zero dynamic imports (`import_audit` clean).
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import sys
from typing import Any, Callable, Mapping

YLL_OUT = "__yll"
YLD_OUT = "__yld"

AGE_POP_ATTR_PRIORITY = (
    "age_population", "age_populations", "age_pop", "population_by_age", "pop_by_age",
    "age_shares", "age_weights", "age_distribution",
    "group_shares", "stratum_shares", "strata_shares", "risk_shares",
    "pop_shares", "population_shares", "group_populations", "stratum_populations",
)
_AGE_POP_INCLUDE_TOKENS = frozenset({"pop", "pops", "population", "populations", "share", "shares",
                                     "weight", "weights", "dist", "distribution", "prop", "proportion"})
_AGE_POP_EXCLUDE_TOKENS = frozenset({"contact", "contacts", "rate", "rates", "mort", "mortality",
                                     "hazard", "hazards", "eff", "efficacy", "coverage", "cov"})
_PER_UNIT_BASES = frozenset({"per_unit", "fixed"})


def _key_tokens(name: str) -> set[str]:
    return {tok for tok in re.split(r"[_\W]+", str(name).lower()) if tok}


def normalize_age_vec(age_groups: list[str], vec: Any) -> dict[str, float] | None:
    """Validate and normalize a mapping or sequence of non-negative finite weights matching `age_groups`."""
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


def compute_age_shares_with_source(
    age_groups: list[str],
    unit_attrs: Mapping[str, Any] | None,
    override_shares: Mapping[str, Any] | None = None,
) -> tuple[dict[str, float], bool]:
    """Return `(shares, from_harness)` matching BE14 semantics.

    `from_harness=True` whenever an authoritative override or unit population/share attribute supplies the weights.
    Uses whole-token matching (not raw substring matching) so keys like `prior_coverage_distribution` or
    `stage_weight` never collide with `"age"`.
    """
    groups = [str(g) for g in (age_groups or ())]
    if not groups:
        return {"all": 1.0}, True
    if isinstance(override_shares, Mapping) and override_shares:
        vals = {g: float(override_shares.get(g, 0.0)) for g in groups}
        tot = sum(vals.values())
        if tot > 0.0 and all(math.isfinite(v) and v >= 0.0 for v in vals.values()):
            return {g: v / tot for g, v in vals.items()}, True
    attrs = unit_attrs if isinstance(unit_attrs, Mapping) else {}
    lower_map = {str(k).lower(): attrs[k] for k in sorted(attrs, key=str)}
    for pname in AGE_POP_ATTR_PRIORITY:
        if pname in lower_map:
            norm = normalize_age_vec(groups, lower_map[pname])
            if norm is not None:
                return norm, True
    for k in sorted(lower_map):
        toks = _key_tokens(k)
        if ("age" in toks and bool(toks & _AGE_POP_INCLUDE_TOKENS)
                and not bool(toks & _AGE_POP_EXCLUDE_TOKENS)):
            norm = normalize_age_vec(groups, lower_map[k])
            if norm is not None:
                return norm, True
    u_sh = 1.0 / len(groups)
    return {g: u_sh for g in groups}, False


# --------------------------------------------------------------------------- Discounting & Murray (1994) YLL
def discount_uniform(start: float, stop: float, rate: float, base_year: float) -> float:
    """Mean continuous discount factor of `(1 + r)^-(t - base_year)` over uniform accrual on `[start, stop]`."""
    t0, t1, r, b = float(start), float(stop), float(rate), float(base_year)
    if t1 <= t0:
        raise ValueError(f"discount_uniform: stop ({t1}) must exceed start ({t0})")
    if r < 0.0:
        raise ValueError(f"discount_uniform: negative rate {r}")
    if r == 0.0:
        return 1.0
    k = math.log(1.0 + r)
    return (math.exp(-k * (t0 - b)) - math.exp(-k * (t1 - b))) / (k * (t1 - t0))


def discount_start_of_year(start: float, stop: float, rate: float, base_year: float) -> float:
    """Sum of start-of-year discount factors `(1 + r)^-(y - base_year)` for annual charges over `[start, stop)`."""
    t0, t1, r, b = float(start), float(stop), float(rate), float(base_year)
    if t1 <= t0:
        raise ValueError(f"discount_start_of_year: stop ({t1}) must exceed start ({t0})")
    if r < 0.0:
        raise ValueError(f"discount_start_of_year: negative rate {r}")
    n_full = int(math.floor(t1 - t0 + 1e-9))
    rem = (t1 - t0) - n_full
    tot = sum((1.0 + r) ** (-(t0 + j - b)) for j in range(n_full))
    if rem > 1e-9:
        tot += rem * ((1.0 + r) ** (-(t0 + n_full - b)))
    return float(tot)


def yll_discounted(remaining_years: float, rate: float) -> float:
    """Continuous discounted remaining life years (Murray 1994, no age weighting): `(1 - exp(-r * L)) / r`."""
    L, r = float(remaining_years), float(rate)
    if L < 0.0 or r < 0.0:
        raise ValueError(f"yll_discounted: remaining_years ({L}) and rate ({r}) must be >= 0")
    if r == 0.0:
        return L
    return (1.0 - math.exp(-r * L)) / r


def interpolate_life_table(pairs: list[tuple[float, float]], age: float) -> float:
    """Linearly interpolate remaining life expectancy at `age` inside table bounds (fails closed outside)."""
    if not pairs:
        raise ValueError("empty life table")
    a = float(age)
    if a < pairs[0][0] or a > pairs[-1][0]:
        raise ValueError(f"age {a:g} lies outside life table range [{pairs[0][0]:g}, {pairs[-1][0]:g}]")
    for i, (ai, exi) in enumerate(pairs):
        if a == ai:
            return float(exi)
        if ai > a:
            a0, ex0 = pairs[i - 1]
            w = (a - a0) / (ai - a0)
            return float(ex0 + w * (exi - ex0))
    return float(pairs[-1][1])


# --------------------------------------------------------------------------- Price indexing & costing
def price_factor(item: Mapping[str, Any], prices: Mapping[str, Any]) -> float:
    """Convert an item's unit price from `price_year` to `prices.base_year`."""
    rule = str(item.get("price_rule") or "as_published")
    if rule == "as_published":
        return 1.0
    b, py = str(prices["base_year"]), str(item["price_year"])
    if rule == "local_index":
        loc = prices["local"]
        xr = {str(k): float(v) for k, v in loc["exchange_rate"].items()}
        li = {str(k): float(v) for k, v in loc["index"].items()}
        return xr[py] / xr[b] * li[b] / li[py]
    idx = {str(k): float(v) for k, v in prices["index"].items()}
    return idx[b] / idx[py]


def resolve_incremental_base(
    pkg_name: str,
    component: str,
    pkg_components: Mapping[str, Any],
) -> str:
    """Find the unique baseline package equal to `pkg_components[pkg_name] - {component}` (fails closed)."""
    without = set(pkg_components[pkg_name]) - {str(component)}
    matches = sorted(str(n) for n, cs in pkg_components.items() if set(cs) == without)
    if not matches:
        raise ValueError(f"no package is {pkg_name} without {component}")
    if len(matches) > 1:
        raise ValueError(
            f"ambiguous incremental baseline for {pkg_name} without {component}: multiple packages {matches}"
        )
    return matches[0]


def item_cost_raw(
    it: Mapping[str, Any],
    unit_row: Mapping[str, Any],
    *,
    components: Mapping[str, Any],
    populations: Mapping[str, Any],
    prices: Mapping[str, Any],
    pkg_name: str | None = None,
    pkg_components: Mapping[str, Any] | None = None,
    outcome_getter: Callable[[Mapping[str, Any], str], Mapping[str, Any]] | None = None,
    floor: bool = False,
    floors_out: list[dict[str, Any]] | None = None,
    uid_col: str | None = None,
) -> float:
    """Exact programme cost of one declared cost item for `(unit_row, pkg_name)` in base-year currency."""
    comp_name = str(it["component"])
    cd = components.get(comp_name) or {}
    basis = str(it["basis"])
    if basis == "per_outcome":
        if outcome_getter is None or pkg_name is None or pkg_components is None:
            raise ValueError(f"cost item {it['id']} is per_outcome: outcome_getter, pkg_name, pkg_components required")
        oc_name = str(it["outcome"])
        raw_v = outcome_getter(unit_row, pkg_name).get(oc_name)
        if isinstance(raw_v, bool) or not isinstance(raw_v, (int, float)) or not math.isfinite(float(raw_v)):
            uid_s = unit_row.get(uid_col) if uid_col else "?"
            raise ValueError(f"outcome {oc_name} for unit {uid_s}, package {pkg_name} is not a number")
        v = float(raw_v)
        if it.get("incremental"):
            try:
                base = resolve_incremental_base(pkg_name, comp_name, pkg_components)
            except ValueError as exc:
                raise ValueError(f"cost item {it['id']}: {exc}") from exc
            raw_b = outcome_getter(unit_row, base).get(oc_name)
            if isinstance(raw_b, bool) or not isinstance(raw_b, (int, float)) or not math.isfinite(float(raw_b)):
                raise ValueError(f"outcome {oc_name} for package {base} is not a number")
            b = float(raw_b)
            diff = v - b
            if floor:
                if diff < 0.0 and floors_out is not None:
                    floors_out.append({
                        "unit": str(unit_row.get(uid_col)) if uid_col else "",
                        "package": pkg_name,
                        "item": it["id"],
                        "increment": diff,
                    })
                v = max(diff, 0.0)
            else:
                v = diff
        q = v
    elif basis in _PER_UNIT_BASES:
        q = 1.0
    else:
        pop_key = cd["eligible"] if basis in ("per_eligible", "per_reached") else it.get("population", "total")
        q = float(unit_row[populations[pop_key]])
        if basis == "per_reached":
            q *= float(cd["reach_share"])
        if basis == "per_commodity":
            q /= float(it["people_per_commodity"])
    return (
        float(it["value"])
        * price_factor(it, prices)
        * q
        * float(it.get("share", 1.0))
        * float(it.get("times", 1.0))
        * float(it.get("years", 1.0))
    )


# --------------------------------------------------------------------------- Aggregation, YLL/YLD & burden anchor
def group_sizes(age_shares: Mapping[str, Any], pops: Mapping[str, Any], unit_row: Mapping[str, Any]) -> dict[str, float]:
    """`{engine group: people}` weighted by each population band's renormalized age shares (fails closed on missing keys)."""
    out: dict[str, float] = {}
    for pm in pops.values():
        gs = pm["age_groups"]
        w = sum(float(age_shares[g]) for g in gs)
        pop_val = float(unit_row[pm["column"]])
        for g in gs:
            out[g] = out.get(g, 0.0) + (float(age_shares[g]) / w * pop_val if w > 0.0 else 0.0)
    return out


def total_unit_population(pops: Mapping[str, Any], unit_row: Mapping[str, Any]) -> float:
    """Sum of declared population-band columns (matches `DirectModel.predict` cost-driver multiplier)."""
    return sum(float(unit_row[pm["column"]]) for pm in pops.values())


def apply_with_yll(
    per_capita: Mapping[str, Mapping[str, Any]],
    yll_info: Mapping[str, Any],
    param_values: Mapping[str, Any] | None = None,
) -> dict[str, dict[str, float]]:
    """Derive per-age `__yll` and (when DALYs are present) `__yld = dalys - __yll` (matches `burden.with_yll`)."""
    de = str(yll_info["deaths"])
    dn = str(yll_info["dalys"])
    weights = yll_info["w"]
    d = per_capita.get(de)
    if not isinstance(d, Mapping):
        raise ValueError(f"YLL: engine result has no per-capita {de} by age group")
    miss = sorted(set(d) - set(weights))
    if miss:
        raise ValueError(f"YLL: engine age groups {miss} missing from daly_parts.yll_per_death_by_age")
    pvals = param_values or {}
    yll = {
        str(g): float(v) * (float(pvals[weights[g]]) if isinstance(weights[g], str) else float(weights[g]))
        for g, v in d.items()
    }
    out = {str(oc): {str(g): float(v) for g, v in m.items()} for oc, m in per_capita.items()}
    out[YLL_OUT] = yll
    if isinstance(per_capita.get(dn), Mapping):
        yld: dict[str, float] = {}
        for g, v in per_capita[dn].items():
            x = float(v) - yll.get(str(g), 0.0)
            if x < -1e-9 * max(abs(float(v)), 1.0):
                raise ValueError(f"YLD: age group {g}: {dn} {float(v):.6g} < YLL {yll.get(str(g), 0.0):.6g}")
            yld[str(g)] = max(x, 0.0)
        out[YLD_OUT] = yld
    return out


def _scale_outcome_dict(d: dict[str, float], fu: Mapping[str, float], comp: Mapping[str, Any] | None,
                        chk: Mapping[str, Any] | None, where: str) -> None:
    orig = dict(d)
    for oc, fac in fu.items():
        if oc in d:
            d[oc] = float(orig[oc]) * float(fac)
    if comp and str(comp["outcome"]) in d:
        if YLL_OUT not in orig or YLD_OUT not in orig:
            raise ValueError(f"{where}: {comp['outcome']} requires {YLL_OUT} and {YLD_OUT} for anchored composition")
        if orig[YLL_OUT] < 0.0 or orig[YLD_OUT] < 0.0:
            raise ValueError(f"{where}: negative YLL/YLD ({orig[YLL_OUT]:.4g}, {orig[YLD_OUT]:.4g})")
        d[str(comp["outcome"])] = float(d[YLL_OUT]) + float(d[YLD_OUT])
    if chk and str(chk["outcome"]) in d:
        yll_k = str(chk["yll"])
        if yll_k not in d:
            raise ValueError(f"{where}: anchored {chk['outcome']} missing {yll_k}")
        yld = float(d[str(chk["outcome"])]) - float(d[yll_k])
        if yld < -1e-9 * max(abs(float(d[str(chk["outcome"])])), 1.0):
            raise ValueError(f"{where}: anchored YLD {yld:.4g} is negative")
        d[YLD_OUT] = max(yld, 0.0)


def apply_unit_burden_anchor(
    y_u: dict[str, dict[str, float]],
    yg_u: dict[str, dict[str, dict[str, float]]],
    cost_u: dict[str, dict[str, float]],
    unit_factors: Mapping[str, float],
    *,
    cost_scaling: Mapping[str, str] | None = None,
    daly_comp: Mapping[str, Any] | None = None,
    daly_check: Mapping[str, Any] | None = None,
    uid: str = "",
) -> None:
    """Apply unit-level burden-anchor scaling in place, including YLL/YLD propagation & DALY recomposition."""
    if not unit_factors:
        return
    fu = {str(k): float(v) for k, v in unit_factors.items()}
    de = str((daly_comp or daly_check or {}).get("deaths") or "")
    if de and de in fu:
        fu[YLL_OUT] = fu[de]
    if daly_comp and str(daly_comp.get("cases") or "") in fu:
        fu[YLD_OUT] = fu[str(daly_comp["cases"])]
    cscale = cost_scaling or {}
    for pname in list(y_u):
        _scale_outcome_dict(y_u[pname], fu, daly_comp, daly_check, f"unit {uid}, {pname}")
        bg = yg_u.get(pname) or {}
        all_groups = sorted({g for m in bg.values() for g in m})
        for g in all_groups:
            gdict = {oc: float(m[g]) for oc, m in bg.items() if g in m}
            _scale_outcome_dict(gdict, fu, daly_comp, daly_check, f"unit {uid}, {pname} group {g}")
            for oc, val in gdict.items():
                bg.setdefault(oc, {})[g] = val
        cdict = cost_u.get(pname) or {}
        for cname, oc_key in cscale.items():
            if oc_key in fu and cname in cdict:
                cdict[cname] = float(cdict[cname]) * float(fu[oc_key])


def apply_outcome_adjustments(
    out_by_unit: dict[str, dict[str, Any]],
    adjustments: list[Mapping[str, Any]] | None,
    pkg_components: Mapping[str, Any],
) -> None:
    """Apply `analysis.outcome_adjustments` counterpart ratios in place (matches `outcome_adjust.py`)."""
    if not adjustments:
        return
    for adj in adjustments:
        comp = str(adj["component"])
        ref = str(adj["reference"])
        val = float(adj["value"])
        pairs: dict[str, str] = {}
        for pname, cs in pkg_components.items():
            s = set(cs)
            if comp in s and ref not in s:
                target = (s - {comp}) | {ref}
                cp = next((n for n, c2 in pkg_components.items() if set(c2) == target), None)
                if cp is not None:
                    pairs[str(pname)] = str(cp)
        for udat in out_by_unit.values():
            y_u, yg_u = udat["y"], udat["y_group"]
            for drv, src in pairs.items():
                if src in y_u:
                    y_u[drv] = {oc: float(v) * val for oc, v in y_u[src].items()}
                if src in yg_u:
                    yg_u[drv] = {
                        oc: {g: float(v) * val for g, v in gmap.items()}
                        for oc, gmap in yg_u[src].items()
                    }


# --------------------------------------------------------------------------- Bundle manifest verification
def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_manifest_digests(
    bundle_dir: str,
    required_files: tuple[str, ...] = (
        "bundle_math.py",
        "model_math.py",
        "reproduce.py",
        "parameters/frozen_state.json",
        "engine/contract.py",
    ),
) -> tuple[int, list[str]]:
    """Fail-closed check of canonical in-bundle paths, symlinks, required files, and SHA-256 digests."""
    mismatches: list[str] = []
    n_checks = 0
    manifest_p = os.path.join(bundle_dir, "manifest.json")
    if os.path.islink(manifest_p) or not os.path.isfile(manifest_p):
        return 0, ["missing or symlinked manifest.json"]
    with open(manifest_p, encoding="utf-8") as f:
        manifest = json.load(f)
    files_map = manifest.get("files") if isinstance(manifest.get("files"), Mapping) else {}
    for req_rel in required_files:
        if req_rel not in files_map:
            mismatches.append(f"manifest missing required entry: {req_rel}")
    bdir_real = os.path.realpath(bundle_dir)
    for rel, exp_sha in sorted(files_map.items()):
        n_checks += 1
        rel_s = str(rel)
        if os.path.isabs(rel_s) or ".." in rel_s.replace("\\", "/").split("/"):
            mismatches.append(f"unsafe manifest path: {rel_s}")
            continue
        fp = os.path.join(bundle_dir, rel_s)
        if os.path.islink(fp):
            mismatches.append(f"symlink refused: {rel_s}")
            continue
        if not os.path.isfile(fp):
            mismatches.append(f"missing file: {rel_s}")
            continue
        if not os.path.realpath(fp).startswith(bdir_real + os.sep):
            mismatches.append(f"path escapes bundle root: {rel_s}")
            continue
        if sha256_file(fp) != exp_sha:
            mismatches.append(f"sha256 mismatch: {rel_s}")
    return n_checks, mismatches


def _self_test() -> int:
    fails: list[str] = []

    def ok(cond: bool, msg: str) -> None:
        print(("PASS " if cond else "FAIL ") + msg)
        if not cond:
            fails.append(msg)

    # BM1: whole-token matching avoids substring collisions ('coverage', 'stage', 'percentage', 'average')
    sh, src = compute_age_shares_with_source(
        ["g0", "g1"],
        {"prior_coverage_distribution": [0.9, 0.1], "stage_weight": [0.8, 0.2], "percentage_pop": [0.7, 0.3]},
    )
    ok((not src) and sh == {"g0": 0.5, "g1": 0.5},
       f"BM1 whole-token BE14 ignores coverage/stage/percentage substrings ({sh}, src={src})")
    sh2, src2 = compute_age_shares_with_source(["g0", "g1"], {"age_group_shares": [0.25, 0.75]})
    ok(src2 and abs(sh2["g0"] - 0.25) < 1e-12, f"BM2 whole-token 'age' + 'shares' matches ({sh2}, src={src2})")

    # BM3: discounting & Murray 1994 YLL match CE11/CE12 reference values
    ok(abs(300.0 * discount_uniform(0, 3, 0.03, 0) - 287.083) < 0.01, "BM3a discount_uniform matches CE12")
    ok(abs(100.0 * discount_start_of_year(0, 3, 0.03, 0) - 291.347) < 0.01, "BM3b discount_start_of_year matches CE12")
    ok(abs(yll_discounted(50.0, 0.03) - (1.0 - math.exp(-1.5)) / 0.03) < 1e-12, "BM3c yll_discounted matches Murray 1994")

    # BM4: interpolate_life_table fails closed outside range
    ok(abs(interpolate_life_table([(0.0, 70.0), (10.0, 60.0)], 5.0) - 65.0) < 1e-12, "BM4a life table interpolation")
    lt_err = False
    try:
        interpolate_life_table([(0.0, 70.0), (10.0, 60.0)], 15.0)
    except ValueError:
        lt_err = True
    ok(lt_err, "BM4b life table fails closed outside range")

    # BM5: resolve_incremental_base rejects missing and ambiguous baselines
    ok(resolve_incremental_base("ab", "b", {"none": [], "a": ["a"], "ab": ["a", "b"]}) == "a", "BM5a unique base")
    amb_err = False
    try:
        resolve_incremental_base("ab", "b", {"a1": ["a"], "a2": ["a"], "ab": ["a", "b"]})
    except ValueError as e:
        amb_err = "ambiguous" in str(e)
    ok(amb_err, "BM5b ambiguous incremental baseline rejected")

    # BM6: YLL/YLD decomposition + burden_anchor DALY recomposition (f_deaths * YLL + f_cases * YLD)
    pc = apply_with_yll(
        {"deaths": {"g0": 0.01, "g1": 0.02}, "cases": {"g0": 0.5, "g1": 0.2}, "dalys": {"g0": 0.6, "g1": 0.7}},
        {"deaths": "deaths", "dalys": "dalys", "w": {"g0": 50.0, "g1": 25.0}},
    )
    ok(abs(pc[YLL_OUT]["g0"] - 0.5) < 1e-12 and abs(pc[YLD_OUT]["g0"] - 0.1) < 1e-12,
       f"BM6a apply_with_yll exact ({pc[YLL_OUT]}, {pc[YLD_OUT]})")
    y_u = {"none": {"deaths": 10.0, "cases": 200.0, YLL_OUT: 500.0, YLD_OUT: 100.0, "dalys": 600.0}}
    yg_u = {"none": {"deaths": {"g0": 10.0}, "cases": {"g0": 200.0}, YLL_OUT: {"g0": 500.0}, YLD_OUT: {"g0": 100.0}, "dalys": {"g0": 600.0}}}
    apply_unit_burden_anchor(
        y_u, yg_u, {"none": {}}, {"deaths": 2.0, "cases": 0.5},
        daly_comp={"outcome": "dalys", "deaths": "deaths", "cases": "cases"}, uid="u1",
    )
    ok(abs(y_u["none"]["dalys"] - 1050.0) < 1e-12 and abs(yg_u["none"]["dalys"]["g0"] - 1050.0) < 1e-12,
       f"BM6b burden_anchor DALY recomposition f_deaths*YLL + f_cases*YLD ({y_u['none']})")

    # BM7: zero-weight band preserves total_unit_population for cost drivers
    pops = {"p1": {"age_groups": ["g0"], "column": "n1"}, "p2": {"age_groups": ["g1"], "column": "n2"}}
    urow = {"n1": 100.0, "n2": 200.0}
    gs = group_sizes({"g0": 1.0, "g1": 0.0}, pops, urow)
    ok(abs(gs["g0"] - 100.0) < 1e-12 and abs(gs["g1"] - 0.0) < 1e-12
       and abs(total_unit_population(pops, urow) - 300.0) < 1e-12,
       f"BM7 zero-weight band keeps total_unit_population=300 ({gs})")

    if fails:
        print(f"FAILED: {len(fails)} case(s)")
        return 1
    print("OK: all bundle_math self-tests passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(_self_test())
