"""Deliverables, numeric invariants, sensitivity, cross-file parity, report audit, and Stage 5 honesty checks."""
from __future__ import annotations

import json
import math
import re
import statistics
from pathlib import Path
from typing import Any

import yaml

from v3._verifier.common import (
    ANSWER_METADATA_KEYS,
    BURDEN_COUNT_TOKENS,
    DOI_RE,
    PMID_RE,
    _DET_SENS_TOKENS,
    _FIXED_INPUT_METRIC_TOKENS,
    _LABEL_REF_RE,
    _PROB_SENS_TOKENS,
    _SCEN_VALUE_COLS,
    _UNTOUCHED_HOLDOUT_RE,
    _collect_prob_draw_counts,
    _detect_workspace_v352,
    _is_ambiguous_burden_metric,
    _is_signed_metric,
    _load_csv_rows,
    _metric_tokens,
    _read_holdout_audit_state,
    _to_float,
    _validate_json_safe_tree,
)

def _extract_report_numbers(txt: str) -> list[float]:
    cleaned = _LABEL_REF_RE.sub(" ", txt)
    rep_nums: list[float] = []
    for m in re.finditer(r"[-+]?\d[\d,]*(?:\.\d+)?(?:\s*(?:thousand|million|billion|[kKmMbB%]))?", cleaned, re.I):
        raw = m.group(0).replace(",", "").strip()
        low = raw.lower()
        mult = 1.0
        if low.endswith("thousand"):
            mult, raw = 1e3, raw[:-8].strip()
        elif low.endswith("million"):
            mult, raw = 1e6, raw[:-7].strip()
        elif low.endswith("billion"):
            mult, raw = 1e9, raw[:-7].strip()
        elif raw.endswith(("k", "K")):
            mult, raw = 1e3, raw[:-1].strip()
        elif raw.endswith(("m", "M")):
            mult, raw = 1e6, raw[:-1].strip()
        elif raw.endswith(("b", "B")):
            mult, raw = 1e9, raw[:-1].strip()
        elif raw.endswith("%"):
            raw = raw[:-1].strip()
        try:
            v = float(raw)
            rep_nums.append(v * mult)
            if mult != 1.0:
                rep_nums.append(v)
        except ValueError:
            pass
    return rep_nums


def _num_in_report(val: float, rep_nums: list[float]) -> bool:
    av = abs(val)
    cands = [val]
    if 0 < av <= 1.0:
        cands.append(val * 100.0)
    for target in cands:
        t_tol = max(0.02 * abs(target), 1e-3)
        for rn in rep_nums:
            if abs(rn - target) <= t_tol:
                return True
    return False


_AUXILIARY_TOP_KEYS = frozenset({"auxiliary_outputs", "aux_outputs", "diagnostics", "diagnostic_outputs"})


def _collect_answer_scalars(
    obj: Any, prefix: str = "", *, skip_auxiliary: bool = False,
) -> list[tuple[str, float]]:
    """Recursively collect substantive numeric scalars across answer.json.

    When `skip_auxiliary=True` (report traceability audit only), skips top-level `auxiliary_outputs` /
    `diagnostics` containers while retaining them in numeric/economic integrity checks.
    """
    found: list[tuple[str, float]] = []
    if isinstance(obj, dict):
        # Structured scalar dict {"point": ..., "ci_low": ..., "ci_high": ...}: capture primary scalar
        # AND continue traversing any non-metadata sibling dicts/lists!
        emitted_primary = False
        primary_keys = ("point", "value", "median", "mean")
        if any(k in obj for k in primary_keys) and not any(
            isinstance(obj.get(k), (dict, list)) for k in primary_keys if k in obj
        ):
            for pk in primary_keys:
                fv = _to_float(obj.get(pk))
                if fv is not None and math.isfinite(fv):
                    found.append((prefix or pk, fv))
                    emitted_primary = True
                    break
        for k, v in obj.items():
            kl = str(k).lower()
            if emitted_primary and kl in primary_keys:
                continue
            if skip_auxiliary and not prefix and kl in _AUXILIARY_TOP_KEYS:
                continue
            if kl in ANSWER_METADATA_KEYS or kl.startswith(("meta", "provenance", "timestamp", "hash")):
                continue
            path = f"{prefix}.{k}" if prefix else str(k)
            if isinstance(v, (dict, list)):
                found.extend(_collect_answer_scalars(v, path, skip_auxiliary=skip_auxiliary))
            elif not emitted_primary:
                fv = _to_float(v)
                if fv is not None and math.isfinite(fv):
                    found.append((path, fv))
    elif isinstance(obj, list):
        # Skip plain 2-element [lo, hi] CI lists
        if len(obj) == 2 and all(isinstance(x, (int, float)) for x in obj):
            return found
        for i, item in enumerate(obj):
            if isinstance(item, dict):
                label = str(item.get("strategy") or item.get("scenario") or item.get("name") or i)
                found.extend(_collect_answer_scalars(item, f"{prefix}[{label}]", skip_auxiliary=skip_auxiliary))
    return found


def check_deliverables(app_dir: Path, hard: list[str], warn: list[str], metrics: dict[str, Any]) -> None:
    req_files = [
        app_dir / "model" / "reproduce.py",
        app_dir / "output" / "model_spec.yaml",
        app_dir / "output" / "bibliography.json",
        app_dir / "output" / "calibration.json",
        app_dir / "output" / "calibration_fit.csv",
        app_dir / "output" / "scenarios.csv",
        app_dir / "output" / "sensitivity.json",
        app_dir / "output" / "answer.json",
        app_dir / "output" / "report.md",
    ]
    for fp in req_files:
        if fp.is_symlink():
            hard.append(f"symlinked required deliverable rejected (Stage 5 lock integrity): {fp.relative_to(app_dir)}")
        elif not fp.is_file():
            hard.append(f"missing required deliverable: {fp.relative_to(app_dir)}")
        elif fp.stat().st_size == 0:
            hard.append(f"empty required deliverable: {fp.relative_to(app_dir)}")

    # P1-10 Fix: Reject symlinks anywhere in locked workspace trees so Stage 5 SHA-256 lock cannot be bypassed
    symlink_hits: list[str] = []
    dc_p = app_dir / "decision_contract.yaml"
    if dc_p.is_symlink():
        symlink_hits.append("decision_contract.yaml")
    for sub in ("model", "output", "data_collected"):
        base = app_dir / sub
        if base.is_symlink():
            symlink_hits.append(sub)
            continue
        if not base.is_dir():
            continue
        for p in sorted(base.rglob("*")):
            if "__pycache__" in p.parts:
                continue
            if p.is_symlink():
                symlink_hits.append(str(p.relative_to(app_dir)))
    if symlink_hits:
        hard.append(
            f"symlinked file/directory rejected inside locked workspace tree: {', '.join(symlink_hits[:5])}"
        )

    for jp in (
        app_dir / "output" / "bibliography.json",
        app_dir / "output" / "calibration.json",
        app_dir / "output" / "sensitivity.json",
        app_dir / "output" / "answer.json",
    ):
        if jp.is_file() and jp.stat().st_size > 0:
            try:
                json.loads(jp.read_text(encoding="utf-8"))
            except Exception as e:
                hard.append(f"invalid JSON in {jp.name}: {e}")

    # P0 Fix #4: Strict 8-slot model_spec.yaml key AND type validation
    ms_p = app_dir / "output" / "model_spec.yaml"
    if ms_p.is_file() and ms_p.stat().st_size > 0:
        try:
            ms = yaml.safe_load(ms_p.read_text(encoding="utf-8"))
            if not isinstance(ms, dict):
                hard.append("output/model_spec.yaml is not a YAML mapping")
            else:
                k_map = {str(k).lower(): v for k, v in ms.items()}
                spec_slots: list[tuple[str, tuple[str, ...], tuple[type, ...]]] = [
                    ("model_type", ("model_type", "paradigm", "type", "architecture"), (str,)),
                    ("population", ("population", "target_population", "demographics", "cohort"), (dict, str)),
                    ("compartments", ("compartments", "states", "health_states"), (list,)),
                    ("parameters", ("parameters", "calibrated_parameters", "fixed_parameters"), (dict, list)),
                    ("interventions", ("interventions", "strategies", "comparators"), (list, dict)),
                    ("time_horizon", ("time_horizon", "horizon", "time_step", "simulation_period"), (dict, str, int, float)),
                    ("outcomes", ("outcomes", "primary_outcomes", "endpoints", "metrics"), (list,)),
                    ("calibration", ("calibration", "calibration_targets", "inference"), (dict, str)),
                ]
                missing_slots: list[str] = []
                bad_type_slots: list[str] = []
                for slot_name, alts, allowed_types in spec_slots:
                    matched_val = None
                    found_slot = False
                    for alt in alts:
                        if alt in k_map and k_map[alt] not in (None, "", [], {}):
                            matched_val = k_map[alt]
                            found_slot = True
                            break
                    if not found_slot:
                        missing_slots.append(slot_name)
                    elif isinstance(matched_val, bool) or not isinstance(matched_val, allowed_types):
                        exp_t = "/".join(t.__name__ for t in allowed_types)
                        bad_type_slots.append(f"{slot_name} (got {type(matched_val).__name__}, expected {exp_t})")

                n_valid = 8 - len(missing_slots) - len(bad_type_slots)
                metrics["model_spec_slots_present"] = f"{8 - len(missing_slots)}/8"
                metrics["model_spec_slots_valid"] = f"{n_valid}/8"
                if missing_slots:
                    hard.append(
                        f"output/model_spec.yaml missing standard top-level slots ({8 - len(missing_slots)}/8): "
                        f"{', '.join(missing_slots)}"
                    )
                if bad_type_slots:
                    hard.append(
                        f"output/model_spec.yaml field-type mismatch: {'; '.join(bad_type_slots)} "
                        f"(e.g. 'compartments' and 'outcomes' must be non-empty YAML lists)"
                    )
                # v3.5.2 Hard Check: Strict acyclic JSON-serializable YAML (catches unquoted ISO dates & YAML .nan)
                js_errs = _validate_json_safe_tree(ms)
                if not js_errs:
                    try:
                        json.dumps(ms, allow_nan=False)
                    except (TypeError, ValueError) as jexc:
                        js_errs.append(str(jexc))
                if js_errs:
                    hard.append(
                        f"output/model_spec.yaml is not JSON-serializable (breaks downstream graders): {'; '.join(js_errs[:3])}"
                    )
        except Exception as e:
            hard.append(f"invalid YAML in output/model_spec.yaml: {e}")

    pngs = list((app_dir / "output").rglob("*.png")) + list((app_dir / "model").rglob("*.png"))
    metrics["n_figures_png"] = len(pngs)
    if len(pngs) < 2:
        warn.append(f"only {len(pngs)} PNG figure(s) found; include >=3 clear diagnostic and decision figures")


def check_invariants_and_policy(app_dir: Path, hard: list[str], warn: list[str], metrics: dict[str, Any]) -> None:
    scen_p = app_dir / "output" / "scenarios.csv"
    if not scen_p.is_file():
        return
    rows = _load_csv_rows(scen_p)
    metrics["n_scenario_rows"] = len(rows)
    if len(rows) < 4:
        hard.append(f"scenarios.csv has only {len(rows)} row(s)")
        return

    n_nan = 0
    missing_points: list[str] = []
    unpaired_bounds: list[str] = []
    neg_counts: list[str] = []
    ambig_neg_burden: list[str] = []
    bad_ci_order: list[str] = []
    pt_outside_ci: list[str] = []
    zero_binary_ci: list[str] = []
    dim_cols = [
        c for c in rows[0].keys()
        if c and c.strip().lower() not in _SCEN_VALUE_COLS and c.strip().lower() not in ("scenario", "strategy")
    ]
    by_scen: dict[str, dict[tuple[str, ...], float]] = {}

    for r in rows:
        scen = str(r.get("scenario") or r.get("strategy") or "").strip()
        met = str(r.get("metric") or "").strip()
        pt = _to_float(r.get("point") if "point" in r else r.get("value"))
        lo = _to_float(r.get("ci_low"))
        hi = _to_float(r.get("ci_high"))
        for raw_c in ("point", "value", "ci_low", "ci_high"):
            if raw_c in r and str(r[raw_c]).strip().lower() in ("nan", "inf", "-inf", "infinity"):
                n_nan += 1
        if pt is None:
            missing_points.append(f"{scen}/{met}")
        elif not math.isfinite(pt):
            n_nan += 1
        else:
            if scen and met:
                dim_k = tuple(str(r.get(c, "")).strip() for c in dim_cols) if dim_cols else (met,)
                by_scen.setdefault(scen, {})[dim_k] = pt
        if (lo is None) != (hi is None):
            unpaired_bounds.append(f"{scen}/{met}")

        # P0 Fix #2: Check non-negativity on point, ci_low, AND ci_high for unsigned burden/count metrics
        vals_to_check = [(lbl, v) for lbl, v in (("point", pt), ("ci_low", lo), ("ci_high", hi)) if v is not None and math.isfinite(v)]
        if met and vals_to_check:
            min_lbl, min_val = min(vals_to_check, key=lambda t: t[1])
            if min_val < -1e-9:
                if not _is_signed_metric(met):
                    neg_counts.append(f"{scen}/{met}({min_lbl})={min_val:.4g}")
                elif _is_ambiguous_burden_metric(met):
                    ambig_neg_burden.append(f"{scen}/{met}({min_lbl})={min_val:.4g}")

        if lo is not None and hi is not None:
            if not (math.isfinite(lo) and math.isfinite(hi)):
                n_nan += 1
            elif lo > hi + 1e-6 * max(1.0, abs(lo), abs(hi)):
                bad_ci_order.append(f"{scen}/{met}: [{lo:.4g}, {hi:.4g}]")
            elif pt is not None and abs(lo) <= 1e-12 and abs(hi) <= 1e-12 and abs(pt) > 1e-6:
                zero_binary_ci.append(f"{scen}/{met}: point={pt:.4g} with [0, 0] CI")
            elif pt is not None and (pt < lo - 1e-4 * max(1.0, abs(lo)) or pt > hi + 1e-4 * max(1.0, abs(hi))):
                pt_outside_ci.append(f"{scen}/{met}: pt={pt:.4g} vs [{lo:.4g}, {hi:.4g}]")

    if n_nan > 0:
        hard.append(f"scenarios.csv contains {n_nan} NaN/Inf numeric value(s)")
    if missing_points:
        hard.append(f"scenarios.csv has {len(missing_points)} missing/non-numeric point estimate(s): {'; '.join(missing_points[:5])}")
    if unpaired_bounds:
        hard.append(f"scenarios.csv has {len(unpaired_bounds)} row(s) with unpaired ci_low/ci_high: {'; '.join(unpaired_bounds[:5])}")
    if neg_counts:
        hard.append(f"negative value(s) on non-negative metric(s) in scenarios.csv: {'; '.join(neg_counts[:5])}")
    if ambig_neg_burden:
        hard.append(
            f"negative value(s) in burden-named metric(s) without explicit signed prefix (net_/incremental_/delta_): "
            f"{'; '.join(ambig_neg_burden[:5])}; rename signed impact columns cleanly as net_<metric> or incremental_<metric>"
        )
    if bad_ci_order:
        hard.append(f"inverted CI bounds (ci_low > ci_high) in scenarios.csv: {'; '.join(bad_ci_order[:5])}")
    if pt_outside_ci:
        hard.append(
            f"point estimate outside [ci_low, ci_high] on {len(pt_outside_ci)} row(s) of scenarios.csv "
            f"(use median as point or ensure ci_low <= point <= ci_high): {'; '.join(pt_outside_ci[:5])}"
        )
    if zero_binary_ci:
        hard.append(
            f"degenerate [0, 0] CI on non-zero point estimate (avoid quantiles of binary 0/1 indicators): "
            f"{'; '.join(zero_binary_ci[:4])}"
        )

    _subvariant_re = re.compile(r"^(.+?)(?:__(?:h\d+|hyp\w*|sens_\w*|tier_\w*|base|ref))$", re.I)

    def _base_arm(name: str) -> str:
        cur = name
        while True:
            m = _subvariant_re.match(cur)
            if not m:
                return cur
            cur = m.group(1)

    snames = sorted(by_scen.keys())
    collapsed: list[str] = []
    for i in range(len(snames)):
        s1 = snames[i]
        m1 = by_scen[s1]
        for j in range(i + 1, len(snames)):
            s2 = snames[j]
            # Do not flag parent vs explicit hypothesis/sensitivity/tier sub-variants (e.g., S1 == S1__H1 when w_H1=1.0)
            if _base_arm(s1) == _base_arm(s2):
                continue
            m2 = by_scen[s2]
            if len(m1) >= 3 and set(m1.keys()) == set(m2.keys()):
                all_same = all(
                    abs(m1[k] - m2[k]) <= 1e-7 * max(1.0, abs(m1[k]), abs(m2[k]))
                    for k in m1
                )
                if all_same:
                    collapsed.append(f"{s1} == {s2} ({len(m1)} identical endpoints)")
    if collapsed:
        hard.append(f"collapsed/duplicate policy strategy arm(s) in scenarios.csv: {'; '.join(collapsed[:4])}")
    metrics["n_scenarios"] = len(snames)

    # v3.5.2 Policy Surface & Economic Invariants (zero false positives on fixed costs, parallel FX, or rare-event tails!)
    _curr_usd_re = re.compile(r"(?:^|_)(?:usd|us_?dollars?)(?:\d{4})?(?:_|$)", re.I)
    _curr_ppp_re = re.compile(r"(?:^|_)(?:ppp|intd|intl|int_?dollars?|international_?dollars?)(?:\d{4})?(?:_|$)", re.I)
    _per_unit_re = re.compile(r"(?:icer|per_daly|per_qaly|per_case|per_death|threshold|wtp|price|ratio)", re.I)

    def _strip_curr(m_name: str) -> str:
        s = re.sub(r"(?:usd|us_?dollars?|ppp|intd|intl|int_?dollars?|international_?dollars?)(?:\d{4})?", "", m_name.lower())
        return re.sub(r"_+", "_", s).strip("_")

    usd_rows: dict[tuple[str, str, tuple[str, ...]], float] = {}
    ppp_rows: dict[tuple[str, str, tuple[str, ...]], float] = {}
    degen_stoch_ci: list[str] = []
    heavy_tail_warns: list[str] = []
    baseline_burdens: dict[tuple[str, tuple[str, ...]], float] = {}
    averted_burdens: list[tuple[str, str, tuple[str, ...], float]] = []

    for r in rows:
        scen = str(r.get("scenario") or r.get("strategy") or "").strip()
        met = str(r.get("metric") or "").strip()
        pt = _to_float(r.get("point") if "point" in r else r.get("value"))
        lo = _to_float(r.get("ci_low"))
        hi = _to_float(r.get("ci_high"))
        med_v = _to_float(r.get("median"))
        mean_v = _to_float(r.get("mean"))
        if not scen or not met or pt is None or not math.isfinite(pt):
            continue
        dim_rest = tuple(
            str(r.get(c, "")).strip() for c in dim_cols
            if c.strip().lower() not in ("metric", "unit", "units")
        )
        toks = _metric_tokens(met)

        # 1. Degenerate zero-width CI on non-zero stochastic primary outcomes (catches [-0.046,-0.046] & 1e-9 fakes!)
        if (
            lo is not None and hi is not None and math.isfinite(lo) and math.isfinite(hi)
            and abs(pt) > 1e-9
            and not (toks & _FIXED_INPUT_METRIC_TOKENS)
            and not (abs(pt) <= 5.0 and abs(pt - round(pt)) < 1e-9)  # allow small discrete integer concentration
            and (hi - lo) < 1e-6 * abs(pt)
        ):
            degen_stoch_ci.append(f"{scen}/{met}: pt={pt:.4g}, width={hi - lo:.2e}")

        # 2. Heavy-tail advisory warning (WARN only when median > 0; never HARD on rare-outbreak zero medians!)
        if mean_v is not None and med_v is not None and math.isfinite(mean_v) and math.isfinite(med_v) and med_v > 1e-9:
            if (mean_v / med_v) > 5.0:
                heavy_tail_warns.append(f"{scen}/{met} (mean/med={mean_v/med_v:.1f}x)")

        # 3. Exact-stem PPP vs USD pairing
        if not _per_unit_re.search(met) and pt > 0.0:
            stem = _strip_curr(met)
            if stem:
                if _curr_usd_re.search(met) and not _curr_ppp_re.search(met):
                    usd_rows[(scen, stem, dim_rest)] = pt
                elif _curr_ppp_re.search(met) and not _curr_usd_re.search(met):
                    ppp_rows[(scen, stem, dim_rest)] = pt

        # 4. Physical bound pairing: averted burden cannot exceed comparator baseline burden on same dimension
        scen_l = scen.lower()
        is_base_scen = bool(re.match(r"^(?:s0(?:_|$)|no_?vacc|no_?int|baseline$|counterfactual_none|unvaccinated)", scen_l))
        if is_base_scen and not _is_signed_metric(met) and (toks & BURDEN_COUNT_TOKENS) and pt > 0.0:
            b_stem = "_".join(sorted(toks & BURDEN_COUNT_TOKENS))
            baseline_burdens[(b_stem, dim_rest)] = max(baseline_burdens.get((b_stem, dim_rest), 0.0), pt)
        elif ("averted" in toks or "prevented" in toks) and (toks & BURDEN_COUNT_TOKENS) and pt > 0.0:
            if not (toks & {"incremental", "inc", "delta", "pct", "percent", "share", "rate", "per"}):
                b_stem = "_".join(sorted(toks & BURDEN_COUNT_TOKENS))
                averted_burdens.append((scen, met, (b_stem, dim_rest), pt))

    if degen_stoch_ci:
        warn.append(
            f"near-zero CI width (<1e-6*|point|) on {len(degen_stoch_ci)} row(s) of scenarios.csv "
            f"(verify whether anchored/censored baseline or collapsed UQ): {'; '.join(degen_stoch_ci[:4])}"
        )
    if heavy_tail_warns:
        warn.append(
            f"extreme heavy-tail skew (mean/median > 5x) on positive outcome(s): {'; '.join(heavy_tail_warns[:4])}; "
            "verify physical population/burden bounds and report medians alongside tail drivers"
        )

    econ_hard: list[str] = []
    econ_warn: list[str] = []
    for k_pair, u_val in usd_rows.items():
        if k_pair in ppp_rows:
            p_val = ppp_rows[k_pair]
            ratio = p_val / max(u_val, 1e-12)
            if ratio > 50.0 or ratio < 0.2:
                econ_hard.append(f"{k_pair[0]}/{k_pair[1]}: PPP/USD={ratio:.1f}x")
            elif ratio > 15.0 or ratio < 0.4:
                econ_warn.append(f"{k_pair[0]}/{k_pair[1]}: PPP/USD={ratio:.1f}x")
    # Also scan answer.json exact-stem USD vs PPP pairs
    ans_p = app_dir / "output" / "answer.json"
    if ans_p.is_file():
        try:
            ans_doc = json.loads(ans_p.read_text(encoding="utf-8"))
            ans_sc = _collect_answer_scalars(ans_doc)
            a_usd: dict[str, float] = {}
            a_ppp: dict[str, float] = {}
            for kp, fv in ans_sc:
                leaf = kp.split(".")[-1]
                if fv <= 0.0 or _per_unit_re.search(leaf):
                    continue
                st = _strip_curr(leaf)
                if not st:
                    continue
                if _curr_usd_re.search(leaf) and not _curr_ppp_re.search(leaf):
                    a_usd[st] = fv
                elif _curr_ppp_re.search(leaf) and not _curr_usd_re.search(leaf):
                    a_ppp[st] = fv
            for st, uv in a_usd.items():
                if st in a_ppp:
                    ratio = a_ppp[st] / max(uv, 1e-12)
                    if ratio > 50.0 or ratio < 0.2:
                        econ_hard.append(f"answer.{st}: PPP/USD={ratio:.1f}x")
                    elif ratio > 15.0 or ratio < 0.4:
                        econ_warn.append(f"answer.{st}: PPP/USD={ratio:.1f}x")
        except Exception:
            pass
    if econ_hard:
        hard.append(
            f"implausible PPP/USD economic conversion ratio (>50x or <0.2x — audit FX/PPP table for rebase outliers): "
            f"{'; '.join(econ_hard[:4])}"
        )
    if econ_warn:
        warn.append(f"elevated PPP/USD conversion ratio (outside [0.4x, 15x]): {'; '.join(econ_warn[:4])}")

    phys_viols: list[str] = []
    for scen, met, bk, av_v in averted_burdens:
        base_v = baseline_burdens.get(bk)
        if base_v is not None and base_v > 0.0 and av_v > 1.02 * base_v:
            phys_viols.append(f"{scen}/{met}={av_v:.4g} exceeds comparator baseline {base_v:.4g}")
    if phys_viols:
        hard.append(
            f"physical bound violation (averted burden exceeds comparator baseline): {'; '.join(phys_viols[:4])}"
        )


def _norm_dom_label(raw: Any) -> str | None:
    s = str(raw or "").strip().lower().replace("-", "_").replace(" ", "_")
    if not s:
        return None
    if s in ("frontier", "on_frontier", "efficient_frontier", "efficient"):
        return "frontier"
    if "strict" in s or s in ("dominated", "strongly_dominated"):
        return "strictly_dominated"
    if "extend" in s or "weak" in s:
        return "extendedly_dominated"
    return None


_CEA_SCOPE_COLS = (
    "perspective", "horizon", "horizon_years", "currency", "discount_rate",
    "subgroup", "stratum", "budget_cap", "unit", "units", "effect_metric", "metric",
)


def check_cea_dominance_consistency(
    app_dir: Path, hard: list[str], warn: list[str], metrics: dict[str, Any],
) -> None:
    """Deterministic audit verifying declared CEA frontier/dominance labels against `v3.lib.cea.efficiency_frontier`.

    Groups rows strictly by `(perspective, horizon, currency, discount_rate, ...)` and `(cost_key, effect_key)`
    using absolute cost/effect columns only, includes unlabeled comparator rows in the hull calculation, and
    applies a relative rounding buffer (`1e-4`) so rounded JSON tables never false-fail.
    """
    from v3.lib.cea import efficiency_frontier

    mismatches_hard: list[str] = []
    mismatches_warn: list[str] = []
    tables_checked = 0

    def _inspect_list(rows: list[Any], src_label: str) -> None:
        nonlocal tables_checked
        # Partition rows by comparison scope AND exact (cost_key, effect_key) basis
        groups: dict[tuple[Any, ...], list[tuple[str, float, float, str | None]]] = {}
        for it in rows:
            if not isinstance(it, dict):
                continue
            nm = str(it.get("strategy") or it.get("scenario") or it.get("name") or "").strip()
            if not nm:
                continue
            cost_k, cost_v = "", None
            for ck in ("cost", "total_cost", "total_cost_usd", "discounted_cost", "net_cost"):
                if ck in it:
                    cv = _to_float(it.get(ck))
                    if cv is not None and math.isfinite(cv):
                        cost_k, cost_v = ck, cv
                        break
            eff_k, eff_v = "", None
            for ek in ("effect", "dalys_averted", "qalys_gained", "total_effect", "effectiveness"):
                if ek in it:
                    ev = _to_float(it.get(ek))
                    if ev is not None and math.isfinite(ev):
                        eff_k, eff_v = ek, ev
                        break
            if cost_v is None or eff_v is None:
                continue
            dom = _norm_dom_label(
                it.get("dominance_status") or it.get("frontier_status") or it.get("dominance") or it.get("status")
            )
            scope_k = (
                cost_k,
                eff_k,
                tuple((sk, str(it.get(sk)).strip().lower()) for sk in _CEA_SCOPE_COLS if it.get(sk) not in (None, "")),
            )
            groups.setdefault(scope_k, []).append((nm, cost_v, eff_v, dom))

        for _, entries in groups.items():
            # Require unique strategy names per scope (skip ungrouped duplicate tables rather than comparing mismatched rows)
            names = [e[0] for e in entries]
            if len(entries) < 2 or len(set(names)) != len(names):
                continue
            if not any(e[3] is not None for e in entries):
                continue
            costs = [e[1] for e in entries]
            effects = [e[2] for e in entries]
            try:
                ef_exact = efficiency_frontier(names, costs, effects)
                # Also compute with relative rounding tolerance to avoid false extended-dominance on rounded equal ICERs
                c_scale = max(1.0, max(abs(x) for x in costs))
                e_scale = max(1.0, max(abs(x) for x in effects))
                tol_round = 1e-4 * max(c_scale / e_scale, 1.0)
                ef_loose = efficiency_frontier(names, costs, effects, tol=min(1e-4, tol_round))
            except Exception:
                continue
            tables_checked += 1
            ef_by_name = {r["strategy"]: r for r in ef_exact}
            loose_by_name = {r["strategy"]: r for r in ef_loose}
            for nm, _, _, decl in entries:
                if decl is None:
                    continue
                true_r = ef_by_name.get(nm)
                loose_r = loose_by_name.get(nm)
                if not true_r or not loose_r:
                    continue
                true_st = str(true_r["status"])
                loose_st = str(loose_r["status"])
                if decl == "frontier" and true_st == "strictly_dominated" and loose_st == "strictly_dominated":
                    mismatches_hard.append(
                        f"{src_label}:{nm} declared '{decl}' but strictly dominated by '{true_r.get('dominated_by')}'"
                    )
                elif decl == "frontier" and true_st == "extendedly_dominated" and loose_st == "extendedly_dominated":
                    mismatches_hard.append(
                        f"{src_label}:{nm} declared '{decl}' but extendedly dominated on convex hull"
                    )
                elif decl != true_st and decl != loose_st:
                    mismatches_warn.append(
                        f"{src_label}:{nm} declared '{decl}' vs efficiency_frontier '{true_st}'"
                    )

    def _walk(obj: Any, path: str) -> None:
        if isinstance(obj, list):
            if len(obj) >= 2 and all(isinstance(x, dict) for x in obj[:5]):
                _inspect_list(obj, path)
            for idx, it in enumerate(obj[:20]):
                if isinstance(it, (dict, list)):
                    _walk(it, f"{path}[{idx}]")
        elif isinstance(obj, dict):
            for k, v in obj.items():
                if isinstance(v, (dict, list)):
                    _walk(v, f"{path}.{k}")

    for fn in ("answer.json", "sensitivity.json"):
        fp = app_dir / "output" / fn
        if not fp.is_file() or fp.is_symlink():
            continue
        try:
            doc = json.loads(fp.read_text(encoding="utf-8"))
        except Exception:
            continue
        if isinstance(doc, (dict, list)):
            _walk(doc, fn)

    metrics["cea_dominance_tables_checked"] = tables_checked
    if mismatches_hard:
        hard.append(
            f"CEA efficiency_frontier dominance contradiction (recompute with v3.lib.cea.efficiency_frontier): "
            f"{'; '.join(mismatches_hard[:4])}"
        )
    if mismatches_warn:
        warn.append(
            f"CEA dominance label discrepancy vs v3.lib.cea.efficiency_frontier: {'; '.join(mismatches_warn[:4])}"
        )


def check_sensitivity_audit(app_dir: Path, hard: list[str], warn: list[str], metrics: dict[str, Any]) -> None:
    """v3.5.2 Monte Carlo draw floor (>=100 unique draws in probabilistic blocks) & baseline parity audit."""
    sens_p = app_dir / "output" / "sensitivity.json"
    if not sens_p.is_file() or sens_p.stat().st_size == 0:
        return
    try:
        sens_doc = json.loads(sens_p.read_text(encoding="utf-8"))
    except Exception:
        return
    if not isinstance(sens_doc, dict):
        return
    draw_entries = _collect_prob_draw_counts(sens_doc)
    if draw_entries:
        min_path, min_draws = min(draw_entries, key=lambda x: x[1])
        metrics["sensitivity_min_prob_draws"] = min_draws
        metrics["sensitivity_prob_blocks_checked"] = len(draw_entries)
        low_hard = [(p, n) for p, n in draw_entries if n < 100 and "secondary" not in p.lower()]
        low_warn = [(p, n) for p, n in draw_entries if 50 <= n < 100 and "secondary" in p.lower()]
        if low_hard:
            hard.append(
                f"insufficient Monte Carlo sensitivity draws (<100 unique draws in probabilistic block): "
                f"{', '.join(f'{p}={n}' for p, n in low_hard[:4])}"
            )
        elif low_warn:
            warn.append(
                f"moderate draw count (50-99) in secondary sensitivity block(s): "
                f"{', '.join(f'{p}={n}' for p, n in low_warn[:4])}"
            )


def check_cross_file_parity(app_dir: Path, hard: list[str], warn: list[str], metrics: dict[str, Any]) -> None:
    """P0 Fix #4b: Verify calibrated posterior medians in model_spec.yaml agree with calibration.json."""
    cal_p = app_dir / "output" / "calibration.json"
    ms_p = app_dir / "output" / "model_spec.yaml"
    if not cal_p.is_file() or not ms_p.is_file():
        return
    try:
        cal_doc = json.loads(cal_p.read_text(encoding="utf-8"))
        ms_doc = yaml.safe_load(ms_p.read_text(encoding="utf-8"))
    except Exception:
        return
    if not isinstance(cal_doc, dict) or not isinstance(ms_doc, dict):
        return
    cal_params = ((cal_doc.get("identifiability") or {}).get("parameters") or {})
    if not isinstance(cal_params, dict) or not cal_params:
        return

    # Flatten numeric posterior parameter dicts inside model_spec.yaml (skipping prior* subtrees!).
    # Preserve ALL entries per parameter name so multi-hypothesis specs (H1 & H2 sharing parameter names)
    # do not overwrite each other; pass if calibration.json matches any listed entry at highest priority.
    ms_vals: dict[str, list[tuple[int, float]]] = {}  # name -> [(priority: 2=explicit post_median, 1=generic, value)]

    def _record_ms(name: str, prio: int, val: float) -> None:
        if not math.isfinite(val):
            return
        ms_vals.setdefault(name, []).append((prio, val))

    def _walk_ms(obj: Any) -> None:
        if isinstance(obj, dict):
            for k, v in obj.items():
                kl = str(k).lower()
                if kl.startswith("prior"):
                    continue
                if k in cal_params:
                    if isinstance(v, (int, float)) and not isinstance(v, bool):
                        _record_ms(k, 1, float(v))
                    elif isinstance(v, dict):
                        for prio, vk in (
                            (2, "post_median"), (2, "posterior_median"),
                            (1, "median"), (1, "value"), (1, "point"),
                        ):
                            fv = _to_float(v.get(vk))
                            if fv is not None:
                                _record_ms(k, prio, fv)
                                break
                elif isinstance(v, (dict, list)):
                    _walk_ms(v)
        elif isinstance(obj, list):
            for item in obj:
                if isinstance(item, dict):
                    nm = str(item.get("name") or "")
                    if nm in cal_params:
                        for prio, vk in (
                            (2, "post_median"), (2, "posterior_median"),
                            (1, "median"), (1, "value"), (1, "point"),
                        ):
                            fv = _to_float(item.get(vk))
                            if fv is not None:
                                _record_ms(nm, prio, fv)
                                break
                    _walk_ms(item)

    _walk_ms(ms_doc)
    drifts: list[str] = []
    for pname, entries in ms_vals.items():
        cal_v = _to_float((cal_params.get(pname) or {}).get("post_median"))
        if cal_v is None or not math.isfinite(cal_v):
            continue
        max_prio = max(p for p, _ in entries)
        cands = [v for p, v in entries if p == max_prio]
        matched_any = any(
            abs(ms_v - cal_v) <= max(1e-4, 0.05 * max(abs(cal_v), abs(ms_v), 1e-9))
            for ms_v in cands
        )
        if not matched_any:
            closest = min(cands, key=lambda v: abs(v - cal_v))
            drifts.append(f"{pname}: model_spec={closest:.4g} vs calibration.json={cal_v:.4g}")
    metrics["cross_file_param_checked"] = len(ms_vals)
    if len(ms_vals) == 0:
        warn.append(
            f"0/{len(cal_params)} calibrated parameter(s) from calibration.json matched by name in model_spec.yaml"
        )
    if drifts:
        hard.append(
            f"cross-file posterior mismatch between model_spec.yaml and calibration.json: {'; '.join(drifts[:5])}"
        )


def check_report_audit(app_dir: Path, hard: list[str], warn: list[str], metrics: dict[str, Any]) -> None:
    rep_p = app_dir / "output" / "report.md"
    bib_p = app_dir / "output" / "bibliography.json"
    ans_p = app_dir / "output" / "answer.json"
    if not rep_p.is_file():
        return
    txt = rep_p.read_text(encoding="utf-8", errors="replace")
    kb = round(len(txt.encode("utf-8")) / 1024.0, 1)
    metrics["report_kb"] = kb
    if kb < 8.0:
        hard.append(f"report.md is too short ({kb} KB < 8 KB); write a thorough decision-ready report")
    elif kb > 75.0:
        warn.append(f"report.md is long ({kb} KB > 75 KB); keep working report crisp (25-55 KB)")

    cov_pct = metrics.get("holdout_ci_coverage_pct")
    if isinstance(cov_pct, (int, float)) and cov_pct < 99.9:
        if re.search(r"100(?:\.0)?%\s+(?:holdout|out[- ]of[- ]sample|empirical|predictive)\s+(?:interval\s+)?coverage", txt, re.I):
            hard.append(
                f"report.md claims 100% holdout coverage, contradicting calibration_fit.csv "
                f"({metrics.get('holdout_ci_coverage')}, {cov_pct:.1f}%)"
            )

    # Holdout-honesty audit: check BOTH holdout_seal_audit.json (host-authoritative) AND holdout_evaluations_log.json
    n_ho_looks, seal_status_aud, pre_unlock_seal_aud = _read_holdout_audit_state(app_dir)
    if seal_status_aud:
        metrics["holdout_seal_status"] = seal_status_aud
    if pre_unlock_seal_aud:
        metrics["holdout_pre_unlock_seal_status"] = pre_unlock_seal_aud
    if n_ho_looks:
        metrics["holdout_eval_looks_logged"] = n_ho_looks
    exposed_seal = seal_status_aud == "unsealed" or pre_unlock_seal_aud in ("unsealed", "partially_sealed")
    if exposed_seal and _UNTOUCHED_HOLDOUT_RE.search(txt):
        hard.append(
            f"report.md claims a 'sealed/untouched/unseen/scored-once' holdout despite holdout_seal_audit.json recording "
            f"seal_status={seal_status_aud!r} (pre_unlock={pre_unlock_seal_aud or seal_status_aud!r}); disclose holdout exposure honestly"
        )
    if n_ho_looks >= 2 and _UNTOUCHED_HOLDOUT_RE.search(txt):
        hard.append(
            f"report.md describes the holdout as 'untouched/unseen/scored-once/single-look' despite audit log "
            f"recording {n_ho_looks} holdout evaluations; disclose development looks honestly"
        )
    for aux_label, aux_p in (
        ("model/reproduce.py", app_dir / "model" / "reproduce.py"),
        ("output/publication_brief.md", app_dir / "output" / "publication_brief.md"),
    ):
        if aux_p.is_file() and not aux_p.is_symlink() and (n_ho_looks >= 2 or exposed_seal):
            try:
                aux_txt = aux_p.read_text(encoding="utf-8", errors="replace")
                if _UNTOUCHED_HOLDOUT_RE.search(aux_txt):
                    hard.append(
                        f"{aux_label} claims 'scored once / untouched / single-look' holdout despite audit recording "
                        f"seal_status={seal_status_aud or 'unknown'!r} (pre_unlock={pre_unlock_seal_aud or seal_status_aud or 'unknown'!r}) "
                        f"and {n_ho_looks} holdout evaluation(s); read audit JSON dynamically"
                    )
            except OSError:
                pass
    if ans_p.is_file():
        try:
            ans_aud = json.loads(ans_p.read_text(encoding="utf-8"))
            if isinstance(ans_aud, dict):
                scope_d = ans_aud.get("scope_declarations") if isinstance(ans_aud.get("scope_declarations"), dict) else {}
                ho_d = ans_aud.get("holdout") if isinstance(ans_aud.get("holdout"), dict) else {}
                for src_lbl, cand_v in (
                    ("answer.json", ans_aud.get("holdout_looks")),
                    ("answer.json.holdout", ho_d.get("holdout_looks")),
                    ("answer.json.scope_declarations", scope_d.get("holdout_looks")),
                ):
                    ans_looks = _to_float(cand_v)
                    if n_ho_looks >= 2 and ans_looks is not None and math.isfinite(ans_looks) and int(ans_looks) < n_ho_looks:
                        hard.append(
                            f"{src_lbl} reports holdout_looks={int(ans_looks)} contradicting authoritative audit count {n_ho_looks}"
                        )
                if exposed_seal and scope_d.get("physically_sealed_holdout") is True:
                    hard.append(
                        f"answer.json claims physically_sealed_holdout=True despite holdout_seal_audit.json "
                        f"seal_status={seal_status_aud!r} (pre_unlock={pre_unlock_seal_aud or seal_status_aud!r})"
                    )
        except Exception:
            pass

    # v3.5.2 Host-Computed K=1 Single-Survivor Honesty Check (guard against empty weights dicts!)
    est_aud = metrics.get("ensemble_stacking_audit")
    if isinstance(est_aud, dict):
        n_mod_w = int(est_aud.get("n_models") or 0)
        n_nz = est_aud.get("n_nonzero_weights")
        eff_n_aud = est_aud.get("effective_n_models")
        if n_mod_w >= 1 and n_nz is not None and int(n_nz) == 1:
            is_v352 = _detect_workspace_v352(app_dir)
            ans_mode = ""
            if ans_p.is_file():
                try:
                    ad = json.loads(ans_p.read_text(encoding="utf-8"))
                    ans_mode = str(ad.get("ensemble_mode") or (ad.get("scope_declarations") or {}).get("ensemble_mode") or "").strip().lower()
                except Exception:
                    pass
            claims_multi = bool(re.search(r"\bmulti[- ]model\s+ensemble\b", txt[:3500], re.I))
            discloses_single = bool(
                re.search(r"\b(?:single[- ]survivor|k\s*=\s*1|effective_n_models\s*[=:]\s*1|1\.00\s*effective|one\s+(?:surviving|qualified|active)\s+model|single\s+model\s+carries\s+100%|weight\s*=\s*1\.0)\b", txt, re.I)
            )
            if is_v352 and ans_mode != "single_survivor_k1":
                hard.append(
                    f"K=1 single-survivor model (n_nonzero_weights={n_nz}, eff_n={eff_n_aud}) must declare "
                    f"answer.json['ensemble_mode'] = 'single_survivor_k1' (got {ans_mode!r})"
                )
            elif claims_multi and not discloses_single:
                hard.append(
                    f"report.md title/summary claims a 'multi-model ensemble' despite only K=1 active model "
                    f"(n_nonzero_weights={n_nz}, eff_n={eff_n_aud}) without disclosing single-survivor downgrade"
                )

    # Commissioned deliverable completeness audit (decision_contract.yaml::required_deliverables + explicit omission phrases)
    dc_p = app_dir / "decision_contract.yaml"
    if dc_p.is_file():
        try:
            dc_doc = yaml.safe_load(dc_p.read_text(encoding="utf-8")) or {}
            req_dels = dc_doc.get("required_deliverables") if isinstance(dc_doc, dict) else None
            if isinstance(req_dels, list):
                missing_del_files: list[str] = []
                for item in req_dels:
                    if isinstance(item, dict) and isinstance(item.get("artifact"), str):
                        art = item["artifact"].strip()
                        if art and not (app_dir / art).is_file():
                            missing_del_files.append(f"{item.get('id', art)} ({art})")
                if missing_del_files:
                    hard.append(
                        f"decision_contract.yaml required_deliverables artifact(s) missing: {', '.join(missing_del_files[:5])}"
                    )
        except Exception:
            pass
    if re.search(r"\b(?:not\s+implemented|left\s+unimplemented|omitted\s+from\s+(?:the\s+)?(?:code|model|reproduce\.py))\b", txt, re.I):
        warn.append(
            "report.md notes a requested mechanism or deliverable was 'not implemented / omitted from code'; "
            "verify no commissioned sensitivity fork or surveillance window was silently dropped"
        )

    if bib_p.is_file():
        try:
            bib_raw = bib_p.read_text(encoding="utf-8")
            bib_doc = json.loads(bib_raw)
            bib_dois = {d.rstrip(".,);:]").lower() for d in DOI_RE.findall(bib_raw)}
            bib_pmids = set(PMID_RE.findall(bib_raw))
            rep_dois = {d.rstrip(".,);:]").lower() for d in DOI_RE.findall(txt)}
            rep_pmids = set(PMID_RE.findall(txt))
            missing_dois = sorted(rep_dois - bib_dois)
            if missing_dois:
                warn.append(f"DOI(s) cited in report.md missing from bibliography.json: {missing_dois[:5]}")
            missing_pmids = sorted(rep_pmids - bib_pmids)
            if missing_pmids:
                warn.append(f"PMID(s) cited in report.md missing from bibliography.json: {missing_pmids[:5]}")
            papers = bib_doc.get("papers") if isinstance(bib_doc, dict) else None
            if not isinstance(papers, list) or len(papers) < 3:
                hard.append(
                    f"bibliography.json must contain a 'papers' list with >=3 verifiable primary sources "
                    f"(found {len(papers) if isinstance(papers, list) else 0})"
                )
            metrics["n_bib_refs"] = len(papers) if isinstance(papers, list) else 0
            params_reg = bib_doc.get("parameters") if isinstance(bib_doc, dict) else None
            if isinstance(params_reg, list):
                n_num = sum(
                    1 for p in params_reg
                    if isinstance(p, dict)
                    and _to_float(p.get("value") if p.get("value") is not None else p.get("point")) is not None
                    and str(p.get("source") or p.get("citation") or p.get("paper_id") or "").strip()
                )
                metrics["n_bib_numeric_params"] = n_num
                if n_num < 4:
                    hard.append(
                        f"bibliography.json 'parameters' list has only {n_num} sourced numeric entries (need >=4)"
                    )
                fixed_p = [
                    p for p in params_reg
                    if isinstance(p, dict)
                    and "calibrat" not in str(p.get("name") or p.get("id") or "").lower()
                    and "posterior" not in str(p.get("source") or "").lower()
                ]
                assumed_p = [
                    p for p in fixed_p
                    if re.search(r"\bassum|\bindicative|\bdefault", str(p.get("source") or ""), re.I)
                ]
                if fixed_p:
                    frac_a = len(assumed_p) / len(fixed_p)
                    metrics["bib_fixed_assumption_frac"] = round(frac_a, 3)
                    if frac_a > 0.35 and len(assumed_p) >= 6:
                        warn.append(
                            f"{len(assumed_p)}/{len(fixed_p)} ({100.0*frac_a:.0f}%) fixed parameters in bibliography.json "
                            f"are labeled 'assumption'"
                        )
            else:
                hard.append("bibliography.json missing 'parameters' list with numeric 'value', 'units', and 'source'")
        except Exception:
            pass

    # P0 Fix #1: Recursive headline scalar traceability across ALL of answer.json <-> report.md
    if ans_p.is_file():
        try:
            ans = json.loads(ans_p.read_text(encoding="utf-8"))
            if not isinstance(ans, dict) or not ans:
                hard.append("answer.json is empty or not a JSON object")
                return
            all_scalars = _collect_answer_scalars(ans, skip_auxiliary=True)
            if not all_scalars:
                if any(k in ans and ans[k] for k in _AUXILIARY_TOP_KEYS):
                    hard.append("answer.json moved all numeric scalars into auxiliary_outputs leaving 0 headline scalars")
                else:
                    warn.append("answer.json contains 0 numeric headline scalars")
                return
            rep_nums = _extract_report_numbers(txt)
            matched = 0
            missing_keys: list[str] = []
            for key_path, fv in all_scalars:
                if _num_in_report(fv, rep_nums):
                    matched += 1
                else:
                    missing_keys.append(f"{key_path}={fv:.4g}")
            frac = matched / len(all_scalars)
            metrics["answer_report_numeric_match"] = f"{matched}/{len(all_scalars)}"
            metrics["answer_report_numeric_match_pct"] = round(100.0 * frac, 1)
            if frac < 0.90:
                hard.append(
                    f"answer.json <-> report.md numeric traceability gap: only {matched}/{len(all_scalars)} "
                    f"({100.0*frac:.1f}% < 90%) headline scalars appear in report.md "
                    f"(missing e.g. {', '.join(missing_keys[:6])})"
                )
        except Exception as e:
            hard.append(f"answer.json audit failed: {e}")


def check_publication_brief_honesty(app_dir: str | Path) -> list[str]:
    """Post-Stage-5 honesty check ensuring newly written publication_brief.md matches holdout_seal_audit.json."""
    root = Path(app_dir)
    pub_p = root / "output" / "publication_brief.md"
    if not pub_p.is_file() or pub_p.is_symlink():
        return []
    n_ho_looks, seal_status_aud, pre_unlock_seal_aud = _read_holdout_audit_state(root)
    exposed_seal = seal_status_aud == "unsealed" or pre_unlock_seal_aud in ("unsealed", "partially_sealed")
    if not (n_ho_looks >= 2 or exposed_seal):
        return []
    try:
        aux_txt = pub_p.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return []
    if _UNTOUCHED_HOLDOUT_RE.search(aux_txt):
        return [
            f"output/publication_brief.md claims 'scored once / untouched / single-look' holdout despite audit recording "
            f"seal_status={seal_status_aud or 'unknown'!r} (pre_unlock={pre_unlock_seal_aud or seal_status_aud or 'unknown'!r}) "
            f"and {n_ho_looks} holdout evaluation(s); disclose holdout looks and seal status accurately"
        ]
    return []

