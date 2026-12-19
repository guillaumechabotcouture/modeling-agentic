"""Deliverables, numeric invariants, CEA dominance, sensitivity, parity, report audit, and brief checks."""
from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

import yaml

from v3._verifier.common import (
    ANSWER_METADATA_KEYS,
    BURDEN_COUNT_TOKENS,
    DOI_RE,
    PMID_RE,
    _FIXED_INPUT_METRIC_TOKENS,
    _LABEL_REF_RE,
    _REJECTED_HYP_CONTAINER_KEYS,
    _SCEN_VALUE_COLS,
    _audit_contracted_sweep_variance,
    _collect_fork_invariance,
    _detect_workspace_v352,
    _detect_workspace_v45,
    _is_ambiguous_burden_metric,
    _is_signed_metric,
    _is_superseded_hist_key,
    _load_csv_rows,
    _metric_tokens,
    _read_holdout_audit_state,
    _safe_read_json,
    _safe_read_yaml,
    _to_float,
    _validate_json_safe_tree,
)
from v3._verifier.repro import _collect_prob_draw_counts

_UNIT_MULTS = {"thousand": 1e3, "million": 1e6, "billion": 1e9, "k": 1e3, "m": 1e6, "b": 1e9}
_AUX_TOP_KEYS = frozenset({
    "auxiliary_outputs", "aux_outputs", "diagnostics", "diagnostic_outputs",
    "lever_flow_audit", "per_lever_flow_audit", "treated_vs_billed_audit",
})
_SUBVARIANT_RE = re.compile(r"^(.+?)(?:__(?:h\d+|hyp\w*|sens_\w*|tier_\w*|base|ref))$", re.I)
_CURR_USD_RE = re.compile(r"(?:^|_)(?:usd|us_?dollars?)(?:\d{4})?(?:_|$)", re.I)
_CURR_PPP_RE = re.compile(r"(?:^|_)(?:ppp|intd|intl|int_?dollars?|international_?dollars?)(?:\d{4})?(?:_|$)", re.I)
_PER_UNIT_RE = re.compile(r"(?:icer|per_daly|per_qaly|per_case|per_death|threshold|wtp|price|ratio)", re.I)
_CEA_SCOPE_COLS = ("perspective", "horizon", "horizon_years", "currency", "discount_rate", "subgroup", "stratum", "budget_cap", "unit", "units", "effect_metric", "metric")
_SCHEMATIC_FILE_RE = re.compile(r"schematic|model[_-]?(?:structure|diagram|policy|flow)|fig1[_-]?model", re.I)
_SCHEMATIC_TEXT_RE = re.compile(
    r"!\[[^\]]*(?:fig(?:ure)?\.?\s*1|schematic|model[_\s-]+(?:structure|diagram|policy)|compartment)[^\]]*\]\([^)]+\)"
    r"|\bfig(?:ure)?\.?\s*1\b[^.\n]{0,80}\b(?:schematic|diagram|model\s+structure|compartment|policy\s+lever)\b", re.I,
)
_BRIEF_TRACE_RULES = (
    ("claim_review_banner", re.compile(r"^\s*#{2,6}\s+(?:claim[- ]review|governance|audit)\b|^\s*(?:STATUS:\s*BLOCKED|>\s*\*\*Host Gate Verdict\*\*)", re.I | re.M)),
    ("holdout_seal_trace", re.compile(r"\b(?:seal_status|holdout_looks|pre_unlock_seal_status|policy_gate_reason)\s*=|\b(?:hard_failures|hard_codes)\b|\[(?:COMPUTE TELEMETRY|STAGE CLOCK)\b", re.I)),
    ("sandbox_or_cli_trace", re.compile(r"\bbwrap:\s|\bTraceback \(most recent call last\)|\bPermissionError\b|^\s*\[v3\]\s|\b(?:exit_code|rc)\s*=\s*\d+", re.I | re.M)),
    ("machine_json_block", re.compile(r"^\s*```|\{\s*\"(?:verdict|ok|status|seal_status|hard_failures)\"\s*:", re.M)),
)
_TAIL_BURDEN_ALL = BURDEN_COUNT_TOKENS | {"outbreak", "outbreaks", "counts", "count", "events", "final_size", "epidemic_size"}
_TAIL_EXCLUDE = frozenset({
    "ess", "rhat", "psrf", "runtime", "elapsed", "seconds", "cost", "costs", "icer", "price", "wtp", "nmb", "inmb",
    "ratio", "factor", "weight", "weights", "loglik", "lpd", "wis", "wape", "rmse", "mape", "mae", "variance",
    "sd", "std", "se", "mcse", "param", "params", "prior", "priors",
    "incremental", "inc", "delta", "diff", "net", "averted", "saved", "spend", "budget", "savings",
    "usd", "dollars", "dollar", "ppp", "change", "pct", "percent", "rate", "rates", "prevalence",
    "share", "prob", "probability", "odds", "rr", "hr", "or",
})
_TAIL_HIST_ATTEMPT_KEYS = frozenset({
    "attempts", "rejected_attempts", "pilot_runs", "prior_attempts", "diagnostic_attempts",
    "failed_attempts", "superseded_attempts", "superseded_fits", "superseded_models", "superseded_runs",
    "prior_fits", "archived_fits", "ess_history", "adaptation_history",
    "attempt_history", "run_history",
})
_TAIL_HIST_STATUSES = frozenset({"superseded", "rejected", "failed_attempt"})
_TAIL_CORE_BLOCKS = frozenset({
    "posterior_predictive", "ppc", "predictive_summary", "predictive_checks", "predictive",
    "pre_lock_sanity", "tail_explosion", "hypotheses", "models", "posterior", "fit",
    "scalar_outputs", "scenarios",
})
_TAIL_SKIP = frozenset({"identifiability", "parameters", "calibrated_parameters", "fixed_parameters", "priors", "compute_telemetry", "stages", "sampler", "ensemble_stacking", "numerical_integrity"}) | _TAIL_HIST_ATTEMPT_KEYS
_TAIL_PPC = frozenset({"posterior_predictive", "ppc", "predictive_summary", "predictive_checks", "predictive", "scenario_summaries", "forecast_summary", "projections", "burden_summary"})


def _check_tail_explosion(
    label: str, metric: str, mean_v: float | None, med_v: float | None, p95_v: float | None,
    *, ci_low: float | None = None, point_v: float | None = None, in_ppc_ctx: bool = False,
) -> str | None:
    toks = _metric_tokens(metric)
    if (toks & _TAIL_EXCLUDE) or not (in_ppc_ctx or (toks & _TAIL_BURDEN_ALL)):
        return None
    if ci_low is not None and math.isfinite(ci_low) and ci_low < 0.0:
        return None
    if point_v is not None and math.isfinite(point_v) and point_v <= 0.0:
        return None
    if med_v is None or not math.isfinite(med_v) or med_v < 1.0:
        return None
    if mean_v is not None and math.isfinite(mean_v) and mean_v > 0.0:
        if (ratio := mean_v / med_v) > 5.0 and abs(mean_v - med_v) > 10.0:
            return f"{label} (mean={mean_v:.4g} vs median={med_v:.4g}, ratio={ratio:.1f}x)"
    if p95_v is not None and math.isfinite(p95_v) and p95_v > 0.0:
        if (ratio_hi := p95_v / med_v) > 20.0 and abs(p95_v - med_v) > 25.0:
            return f"{label} (p95/ci_high={p95_v:.4g} vs median={med_v:.4g}, ratio={ratio_hi:.1f}x)"
    return None


def _tail_is_disqualified_child(
    key_l: str,
    sub: dict[str, Any],
    w_map: dict[str, float] | None,
    *,
    w_primary: dict[str, float] | None = None,
    multi_model_reg_active: bool = False,
    in_rejected_container: bool = False,
    in_active_hyp: bool = False,
) -> bool:
    # Disable hypothesis-disqualification exemptions when no weight map is provided (e.g. answer.json)
    # or when traversing children inside an active hypothesis (prevents H1.deaths self-exemption).
    if w_map is None or in_active_hyp or not key_l or key_l in _TAIL_CORE_BLOCKS or sub.get("disqualified_after_unlock") is True:
        return False
    st_l = str(sub.get("status") or "").strip().lower()
    explicit_rej = (
        in_rejected_container
        or sub.get("disqualified") is True
        or sub.get("discarded") is True
        or st_l in ("discarded", "excluded", "warmup", "rejected", "disqualified")
    )
    has_other_primary_active = bool(
        w_primary and any(wk != key_l and wv > 0.05 for wk, wv in w_primary.items())
    )
    w_eff = (
        w_primary
        if (w_primary and explicit_rej and not multi_model_reg_active and key_l in w_primary and has_other_primary_active)
        else w_map
    )
    if w_eff and key_l in w_eff and w_eff[key_l] > 1e-6:
        return False
    has_other_active = bool(w_eff and any(wk != key_l and wv > 0.05 for wk, wv in w_eff.items()))
    is_hyp_or_rej = in_rejected_container or bool(w_eff and key_l in w_eff)
    if in_rejected_container:
        return has_other_active
    if sub.get("discarded") is True or st_l in ("discarded", "excluded", "warmup"):
        if key_l in ("pilot", "warmup", "burnin", "burn_in"):
            return not (w_eff and not has_other_active)
        return has_other_active and is_hyp_or_rej
    if sub.get("disqualified") is True or st_l in ("rejected", "disqualified"):
        return has_other_active and is_hyp_or_rej
    return bool(w_eff and key_l in w_eff and w_eff[key_l] <= 1e-6 and has_other_active)


def _scan_dict_tail_explosion(
    obj: Any,
    prefix: str,
    out: list[str],
    *,
    in_ppc_ctx: bool = False,
    in_list_item: bool = False,
    w_map: dict[str, float] | None = None,
    in_active_hyp: bool = False,
    w_primary: dict[str, float] | None = None,
    multi_model_reg_active: bool = False,
    in_rejected_container: bool = False,
) -> None:
    if isinstance(obj, dict):
        leaf_k = prefix.split(".")[-1].split("[", 1)[0].lower() if prefix else ""
        item_k = (
            str(obj.get("hypothesis") or obj.get("hypothesis_id") or obj.get("model") or obj.get("id") or obj.get("name") or "").strip().lower()
            if in_list_item
            else ""
        )
        eff_leaf_k = item_k or leaf_k
        st_l = str(obj.get("status") or "").strip().lower()
        is_weighted_leaf = bool(w_map and eff_leaf_k in w_map and w_map[eff_leaf_k] > 1e-6)
        if eff_leaf_k not in _TAIL_CORE_BLOCKS and not is_weighted_leaf and not in_active_hyp and obj.get("disqualified_after_unlock") is not True:
            _has_other_active_w = bool(w_map and any(wk != eff_leaf_k and wv > 0.05 for wk, wv in w_map.items()))
            _allow_discard_early = (
                not in_rejected_container
                and leaf_k not in _REJECTED_HYP_CONTAINER_KEYS
                and (
                    (eff_leaf_k in ("pilot", "warmup", "burnin", "burn_in") and not (w_map and not _has_other_active_w))
                    or (_has_other_active_w and bool(w_map and eff_leaf_k in w_map))
                )
            )
            if _allow_discard_early and (obj.get("discarded") is True or st_l in ("discarded", "excluded", "warmup")):
                return
            if in_list_item and leaf_k not in _REJECTED_HYP_CONTAINER_KEYS and st_l in _TAIL_HIST_STATUSES:
                return
        mean_v = _to_float(obj.get("mean"))
        med_v = next((_to_float(obj[k]) for k in ("median", "p50", "q50") if k in obj and _to_float(obj[k]) is not None), None)
        p95_v = next((_to_float(obj[k]) for k in ("p95", "q95", "ci_high", "p975", "q975", "upper") if k in obj and _to_float(obj[k]) is not None), None)
        lo_v = next((_to_float(obj[k]) for k in ("ci_low", "p025", "q025", "p05", "q05", "lower") if k in obj and _to_float(obj[k]) is not None), None)
        pt_v = _to_float(obj.get("point") if "point" in obj else obj.get("value"))
        if med_v is None and (mean_v is not None or p95_v is not None):
            med_v = pt_v
        met_name = str(obj.get("metric") or prefix.split(".")[-1])
        if (hit := _check_tail_explosion(prefix, met_name, mean_v, med_v, p95_v, ci_low=lo_v, point_v=pt_v, in_ppc_ctx=in_ppc_ctx)):
            out.append(hit)
        sib_keys = {str(x).strip().lower() for x in obj}
        for k, v in obj.items():
            kl = str(k).lower()
            c_active = in_active_hyp or bool(w_map and kl in w_map and w_map[kl] > 1e-6)
            if (kl in _TAIL_SKIP and not c_active) or _is_superseded_hist_key(kl, w_map, in_active_hyp=in_active_hyp, sibling_keys=sib_keys):
                continue
            if isinstance(v, dict) and _tail_is_disqualified_child(
                kl, v, w_map,
                w_primary=w_primary,
                multi_model_reg_active=multi_model_reg_active,
                in_rejected_container=in_rejected_container,
                in_active_hyp=in_active_hyp,
            ):
                continue
            c_rej = (kl in _REJECTED_HYP_CONTAINER_KEYS) and not c_active
            if isinstance(v, (dict, list)):
                _scan_dict_tail_explosion(
                    v, f"{prefix}.{k}", out,
                    in_ppc_ctx=in_ppc_ctx or kl in _TAIL_PPC,
                    in_list_item=False,
                    w_map=w_map,
                    in_active_hyp=c_active,
                    w_primary=w_primary,
                    multi_model_reg_active=multi_model_reg_active,
                    in_rejected_container=c_rej,
                )
    elif isinstance(obj, list):
        for idx, it in enumerate(obj[:30]):
            if isinstance(it, dict):
                it_k = str(
                    it.get("hypothesis") or it.get("hypothesis_id") or it.get("model") or it.get("id") or it.get("name") or ""
                ).strip().lower()
                if it_k and _tail_is_disqualified_child(
                    it_k, it, w_map,
                    w_primary=w_primary,
                    multi_model_reg_active=multi_model_reg_active,
                    in_rejected_container=in_rejected_container,
                    in_active_hyp=in_active_hyp,
                ):
                    continue
                item_lbl = it.get("hypothesis") or it.get("hypothesis_id") or it.get("model") or it.get("metric") or it.get("scenario") or it.get("strategy") or it.get("name") or it.get("id") or idx
                it_active = in_active_hyp or bool(it_k and w_map and it_k in w_map and w_map[it_k] > 1e-6)
                _scan_dict_tail_explosion(
                    it,
                    f"{prefix}[{item_lbl}]",
                    out,
                    in_ppc_ctx=in_ppc_ctx,
                    in_list_item=True,
                    w_map=w_map,
                    in_active_hyp=it_active,
                    w_primary=w_primary,
                    multi_model_reg_active=multi_model_reg_active,
                    in_rejected_container=False,
                )


def _extract_report_numbers(txt: str) -> list[float]:
    rep_nums: list[float] = []
    for m in re.finditer(r"[-+]?\d[\d,]*(?:\.\d+)?(?:\s*(?:thousand|million|billion|[kKmMbB%]))?", _LABEL_REF_RE.sub(" ", txt), re.I):
        raw, mult = m.group(0).replace(",", "").strip(), 1.0
        for suf, fac in _UNIT_MULTS.items():
            if raw.lower().endswith(suf):
                mult, raw = fac, raw[:-len(suf)].strip()
                break
        try:
            v = float(raw[:-1].strip() if raw.endswith("%") else raw)
            rep_nums.append(v * mult)
            if mult != 1.0:
                rep_nums.append(v)
        except ValueError:
            pass
    return rep_nums


def _num_in_report(val: float, rep_nums: list[float]) -> bool:
    cands = [val, val * 100.0] if 0 < abs(val) <= 1.0 else [val]
    return any(abs(rn - t) <= max(0.02 * abs(t), 1e-3) for t in cands for rn in rep_nums)


def _collect_answer_scalars(obj: Any, prefix: str = "", *, skip_auxiliary: bool = False) -> list[tuple[str, float]]:
    found: list[tuple[str, float]] = []
    if isinstance(obj, dict):
        pks = ("point", "value", "median", "mean")
        emitted = False
        if any(k in obj for k in pks) and not any(isinstance(obj.get(k), (dict, list)) for k in pks if k in obj):
            for pk in pks:
                if (fv := _to_float(obj.get(pk))) is not None and math.isfinite(fv):
                    found.append((prefix or pk, fv))
                    emitted = True
                    break
        for k, v in obj.items():
            kl = str(k).lower()
            if (emitted and kl in pks) or (skip_auxiliary and not prefix and kl in _AUX_TOP_KEYS) or kl in ANSWER_METADATA_KEYS or kl.startswith(("meta", "provenance", "timestamp", "hash")):
                continue
            path = f"{prefix}.{k}" if prefix else str(k)
            if isinstance(v, (dict, list)):
                found.extend(_collect_answer_scalars(v, path, skip_auxiliary=skip_auxiliary))
            elif not emitted and (fv := _to_float(v)) is not None and math.isfinite(fv):
                found.append((path, fv))
    elif isinstance(obj, list) and not (len(obj) == 2 and all(isinstance(x, (int, float)) for x in obj)):
        for i, it in enumerate(obj):
            if isinstance(it, dict):
                found.extend(_collect_answer_scalars(it, f"{prefix}[{it.get('strategy') or it.get('scenario') or it.get('name') or i}]", skip_auxiliary=skip_auxiliary))
    return found


def check_deliverables(app_dir: Path, hard: list[str], warn: list[str], metrics: dict[str, Any]) -> None:
    req = ("model/reproduce.py", "output/model_spec.yaml", "output/bibliography.json", "output/calibration.json",
           "output/calibration_fit.csv", "output/scenarios.csv", "output/sensitivity.json", "output/answer.json", "output/report.md")
    for rel in req:
        fp = app_dir / rel
        if fp.is_symlink():
            hard.append(f"symlinked required deliverable rejected (Stage 5 lock integrity): {rel}")
        elif not fp.is_file():
            hard.append(f"missing required deliverable: {rel}")
        elif fp.stat().st_size == 0:
            hard.append(f"empty required deliverable: {rel}")

    syms = ["decision_contract.yaml"] if (app_dir / "decision_contract.yaml").is_symlink() else []
    for sub in ("model", "output", "data_collected"):
        base = app_dir / sub
        if base.is_symlink():
            syms.append(sub)
        elif base.is_dir():
            syms.extend(str(p.relative_to(app_dir)) for p in sorted(base.rglob("*")) if "__pycache__" not in p.parts and p.is_symlink())
    if syms:
        hard.append(f"symlinked file/directory rejected inside locked workspace tree: {', '.join(syms[:5])}")

    for fn in ("bibliography.json", "calibration.json", "sensitivity.json", "answer.json"):
        jp = app_dir / "output" / fn
        if jp.is_file() and jp.stat().st_size > 0:
            try:
                json.loads(jp.read_text(encoding="utf-8"))
            except Exception as e:
                hard.append(f"invalid JSON in {jp.name}: {e}")

    ms_p = app_dir / "output" / "model_spec.yaml"
    if ms_p.is_file() and ms_p.stat().st_size > 0:
        try:
            ms = yaml.safe_load(ms_p.read_text(encoding="utf-8"))
            if not isinstance(ms, dict):
                hard.append("output/model_spec.yaml is not a YAML mapping")
            else:
                k_map = {str(k).lower(): v for k, v in ms.items()}
                slots = (
                    ("model_type", ("model_type", "paradigm", "type", "architecture"), (str,)),
                    ("population", ("population", "target_population", "demographics", "cohort"), (dict, str)),
                    ("compartments", ("compartments", "states", "health_states"), (list,)),
                    ("parameters", ("parameters", "calibrated_parameters", "fixed_parameters"), (dict, list)),
                    ("interventions", ("interventions", "strategies", "comparators"), (list, dict)),
                    ("time_horizon", ("time_horizon", "horizon", "time_step", "simulation_period"), (dict, str, int, float)),
                    ("outcomes", ("outcomes", "primary_outcomes", "endpoints", "metrics"), (list,)),
                    ("calibration", ("calibration", "calibration_targets", "inference"), (dict, str)),
                )
                miss, bad_t = [], []
                for sn, alts, allowed in slots:
                    val = next((k_map[a] for a in alts if a in k_map and k_map[a] not in (None, "", [], {})), None)
                    if val is None:
                        miss.append(sn)
                    elif isinstance(val, bool) or not isinstance(val, allowed):
                        bad_t.append(f"{sn} (got {type(val).__name__}, expected {'/'.join(t.__name__ for t in allowed)})")
                metrics["model_spec_slots_present"] = f"{8 - len(miss)}/8"
                metrics["model_spec_slots_valid"] = f"{8 - len(miss) - len(bad_t)}/8"
                if miss:
                    hard.append(f"output/model_spec.yaml missing standard top-level slots ({8 - len(miss)}/8): {', '.join(miss)}")
                if bad_t:
                    hard.append(f"output/model_spec.yaml field-type mismatch: {'; '.join(bad_t)}")
                js_errs = _validate_json_safe_tree(ms)
                if not js_errs:
                    try:
                        json.dumps(ms, allow_nan=False)
                    except (TypeError, ValueError) as exc:
                        js_errs.append(str(exc))
                if js_errs:
                    hard.append(f"output/model_spec.yaml is not JSON-serializable: {'; '.join(js_errs[:3])}")
                if _detect_workspace_v45(app_dir):
                    has_fixed_prov = any(
                        k in k_map and isinstance(k_map[k], (list, dict)) and len(k_map[k]) > 0
                        for k in ("fixed_parameters", "parameter_provenance", "fixed_parameter_provenance")
                    )
                    if not has_fixed_prov:
                        warn.append("output/model_spec.yaml missing explicit fixed-parameter provenance ('fixed_parameters' non-empty list/dict with values, sources, and rationale)")
                    has_topo_rat = any(
                        k in k_map and isinstance(k_map[k], str) and len(k_map[k].strip()) >= 15 and len(re.findall(r"[A-Za-z]{2,}", k_map[k])) >= 3
                        for k in ("base_topology_rationale", "topology_rationale", "compartment_topology_rationale")
                    )
                    if not has_topo_rat:
                        warn.append("output/model_spec.yaml missing concise 'base_topology_rationale' explaining base compartment structure")
        except Exception as e:
            hard.append(f"invalid YAML in output/model_spec.yaml: {e}")

    pngs = list((app_dir / "output").rglob("*.png")) + list((app_dir / "model").rglob("*.png"))
    metrics["n_figures_png"] = len(pngs)
    if len(pngs) < 2:
        warn.append(f"only {len(pngs)} PNG figure(s) found; include >=3 clear diagnostic and decision figures")


def _strip_curr(m_name: str) -> str:
    return re.sub(r"_+", "_", re.sub(r"(?:usd|us_?dollars?|ppp|intd|intl|int_?dollars?|international_?dollars?)(?:\d{4})?", "", m_name.lower())).strip("_")


def _extract_leaf_num(val: Any) -> float | None:
    if (fv := _to_float(val)) is not None:
        return fv if math.isfinite(fv) else None
    if isinstance(val, dict):
        return next((v for k in ("point", "value", "median", "mean") if (v := _to_float(val.get(k))) is not None and math.isfinite(v)), None)
    return None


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
    missing_pts, unpaired, neg_cnt, ambig_neg, bad_ci, pt_out, zero_bin, degen_ci, tail_hard, averted = [], [], [], [], [], [], [], [], [], []
    base_burdens: dict[tuple[str, tuple[str, ...]], float] = {}
    dim_cols = [c for c in rows[0].keys() if c and c.strip().lower() not in _SCEN_VALUE_COLS and c.strip().lower() not in ("scenario", "strategy")]
    by_scen: dict[str, dict[tuple[str, ...], float]] = {}
    # Issue #561 #1: Track deaths_averted vs dalys_averted sign inversions per (scenario, scope, estimand_kind, comparator)
    dm_sign_rows: dict[tuple[str, tuple[str, ...], str, str], dict[str, tuple[str, float, float | None, float | None]]] = {}
    scen_has_daly_decomp_rows: set[tuple[str, tuple[str, ...], str, str]] = set()

    for r in rows:
        scen, met = str(r.get("scenario") or r.get("strategy") or "").strip(), str(r.get("metric") or "").strip()
        pt = _to_float(r.get("point") if "point" in r else r.get("value"))
        lo, hi, mean_v = _to_float(r.get("ci_low")), _to_float(r.get("ci_high")), _to_float(r.get("mean"))
        med_col = next((_to_float(r[c]) for c in ("median", "p50", "q50") if c in r and _to_float(r[c]) is not None), None)
        p95_v = next((_to_float(r[c]) for c in ("p95", "q95", "ci_high", "p975", "q975", "upper") if c in r and _to_float(r[c]) is not None), None)
        n_nan += sum(1 for rc in ("point", "value", "ci_low", "ci_high") if rc in r and str(r[rc]).strip().lower() in ("nan", "inf", "-inf", "infinity"))
        if pt is None:
            missing_pts.append(f"{scen}/{met}")
        elif not math.isfinite(pt):
            n_nan += 1
        elif scen and met:
            by_scen.setdefault(scen, {})[tuple(str(r.get(c, "")).strip() for c in dim_cols) if dim_cols else (met,)] = pt
        if (lo is None) != (hi is None):
            unpaired.append(f"{scen}/{met}")
        vals_chk = [(l, v) for l, v in (("point", pt), ("ci_low", lo), ("ci_high", hi)) if v is not None and math.isfinite(v)]
        if met and vals_chk:
            mlbl, mval = min(vals_chk, key=lambda t: t[1])
            if mval < -1e-9:
                if not _is_signed_metric(met):
                    neg_cnt.append(f"{scen}/{met}({mlbl})={mval:.4g}")
                elif _is_ambiguous_burden_metric(met):
                    ambig_neg.append(f"{scen}/{met}({mlbl})={mval:.4g}")
        if lo is not None and hi is not None:
            if not (math.isfinite(lo) and math.isfinite(hi)):
                n_nan += 1
            elif lo > hi + 1e-6 * max(1.0, abs(lo), abs(hi)):
                bad_ci.append(f"{scen}/{met}: [{lo:.4g}, {hi:.4g}]")
            elif pt is not None and abs(lo) <= 1e-12 and abs(hi) <= 1e-12 and abs(pt) > 1e-6:
                zero_bin.append(f"{scen}/{met}: point={pt:.4g} with [0, 0] CI")
            elif pt is not None and (pt < lo - 1e-4 * max(1.0, abs(lo)) or pt > hi + 1e-4 * max(1.0, abs(hi))):
                pt_out.append(f"{scen}/{met}: pt={pt:.4g} vs [{lo:.4g}, {hi:.4g}]")
        if not scen or not met or pt is None or not math.isfinite(pt):
            continue
        dim_rest = tuple(str(r.get(c, "")).strip() for c in dim_cols if c.strip().lower() not in ("metric", "unit", "units"))
        toks = _metric_tokens(met)
        if lo is not None and hi is not None and math.isfinite(lo) and math.isfinite(hi) and abs(pt) > 1e-9 and not (toks & _FIXED_INPUT_METRIC_TOKENS) and not (abs(pt) <= 5.0 and abs(pt - round(pt)) < 1e-9) and (hi - lo) < 1e-6 * abs(pt):
            degen_ci.append(f"{scen}/{met}: pt={pt:.4g}, width={hi - lo:.2e}")
        lo_tail = lo if lo is not None else next((_to_float(r[c]) for c in ("p025", "q025", "p05", "q05", "lower") if c in r and _to_float(r[c]) is not None), None)
        if (hit := _check_tail_explosion(f"scenarios.csv:{scen}/{met}", met, mean_v, med_col if med_col is not None else pt, p95_v, ci_low=lo_tail, point_v=pt)):
            tail_hard.append(hit)
        if re.match(r"^(?:s0(?:_|$)|no_?vacc|no_?int|baseline$|counterfactual_none|unvaccinated)", scen.lower()) and not _is_signed_metric(met) and (toks & BURDEN_COUNT_TOKENS) and pt > 0.0:
            bk = ("_".join(sorted(toks & BURDEN_COUNT_TOKENS)), dim_rest)
            base_burdens[bk] = max(base_burdens.get(bk, 0.0), pt)
        elif ("averted" in toks or "prevented" in toks) and (toks & BURDEN_COUNT_TOKENS) and pt > 0.0 and not (toks & {"incremental", "inc", "delta", "pct", "percent", "share", "rate", "per"}):
            averted.append((scen, met, ("_".join(sorted(toks & BURDEN_COUNT_TOKENS)), dim_rest), pt))
        # Track deaths_averted vs total dalys_averted per (scenario, scope, estimand_kind, comparator) for #561
        _DM_SKIP = {"per", "rate", "pct", "percent", "share", "ratio", "cost", "icer", "usd", "ppp", "price", "wtp"}
        if (toks & {"averted", "prevented", "avoided"}) and not (toks & _DM_SKIP):
            est_kind = "incremental" if (toks & {"incremental", "inc", "delta", "marginal"}) else "total"
            m_vs = re.search(r"(?:^|_)(?:vs|versus)_([a-z0-9_]+)$", met.lower())
            comp_key = str(r.get("comparator") or (m_vs.group(1) if m_vs else "")).strip().lower()
            dm_key = (scen, dim_rest, est_kind, comp_key)
            if (toks & {"yll", "yld", "sequelae"}) and ("dalys" in toks or "daly" in toks or "yll" in toks or "yld" in toks):
                scen_has_daly_decomp_rows.add(dm_key)
            elif ("deaths" in toks or "death" in toks) and not (toks & {"dalys", "daly", "qalys", "qaly"}):
                prev_d = dm_sign_rows.get(dm_key, {}).get("deaths")
                if prev_d is None or pt < prev_d[1]:
                    dm_sign_rows.setdefault(dm_key, {})["deaths"] = (met, pt, lo, hi)
            elif ("dalys" in toks or "daly" in toks) and not (toks & {"yll", "yld", "acute", "post", "sequelae", "deaths", "death"}):
                prev_y = dm_sign_rows.get(dm_key, {}).get("dalys")
                if prev_y is None or pt > prev_y[1]:
                    dm_sign_rows.setdefault(dm_key, {})["dalys"] = (met, pt, lo, hi)

    if n_nan:
        hard.append(f"scenarios.csv contains {n_nan} NaN/Inf numeric value(s)")
    for items, msg in (
        (missing_pts, "scenarios.csv has {n} missing/non-numeric point estimate(s): {s}"),
        (unpaired, "scenarios.csv has {n} row(s) with unpaired ci_low/ci_high: {s}"),
        (neg_cnt, "negative value(s) on non-negative metric(s) in scenarios.csv: {s}"),
        (ambig_neg, "negative value(s) in burden-named metric(s) without explicit signed prefix (net_/incremental_/delta_): {s}"),
        (bad_ci, "inverted CI bounds (ci_low > ci_high) in scenarios.csv: {s}"),
        (pt_out, "point estimate outside [ci_low, ci_high] on {n} row(s) of scenarios.csv: {s}"),
        (zero_bin, "degenerate [0, 0] CI on non-zero point estimate: {s}"),
    ):
        if items:
            hard.append(msg.format(n=len(items), s="; ".join(items[:5])))
    if degen_ci:
        warn.append(f"near-zero CI width (<1e-6*|point|) on {len(degen_ci)} row(s) of scenarios.csv: {'; '.join(degen_ci[:4])}")

    def _base_arm(name: str) -> str:
        while (m := _SUBVARIANT_RE.match(name)):
            name = m.group(1)
        return name

    snames = sorted(by_scen)
    collapsed = [
        f"{s1} == {s2} ({len(by_scen[s1])} identical endpoints)"
        for i, s1 in enumerate(snames) for s2 in snames[i + 1:]
        if _base_arm(s1) != _base_arm(s2) and len(by_scen[s1]) >= 3 and set(by_scen[s1]) == set(by_scen[s2])
        and all(abs(by_scen[s1][k] - by_scen[s2][k]) <= 1e-7 * max(1.0, abs(by_scen[s1][k]), abs(by_scen[s2][k])) for k in by_scen[s1])
    ]
    if collapsed:
        warn.append(f"identical policy strategy arm(s) in scenarios.csv (verify in Stage 4a): {'; '.join(collapsed[:4])}")
    metrics["n_scenarios"] = len(snames)

    if isinstance(ans_doc := _safe_read_json(app_dir / "output" / "answer.json"), dict):
        _scan_dict_tail_explosion(ans_doc, "answer.json", tail_hard)
        sc_blk = ans_doc.get("scalar_outputs") if isinstance(ans_doc.get("scalar_outputs"), dict) else {}
        if sc_blk:
            aux_mism = [
                f"{k}: scalar_outputs={v1:.4g} vs {ak}={v2:.4g}"
                for ak in _AUX_TOP_KEYS if isinstance(ans_doc.get(ak), dict)
                for k, sv in sc_blk.items() if k in ans_doc[ak]
                for v1, v2 in ((_extract_leaf_num(sv), _extract_leaf_num(ans_doc[ak][k])),)
                if v1 is not None and v2 is not None and abs(v1 - v2) > max(1e-4, 0.05 * max(abs(v1), abs(v2), 1e-9))
            ]
            if aux_mism:
                hard.append(f"answer.json scalar_outputs vs auxiliary_outputs numeric mismatch: {'; '.join(aux_mism[:4])}")

    if tail_hard:
        hard.append(f"TAIL_EXPLOSION: explosive predictive/scenario tail detected: {'; '.join(tail_hard[:4])}")
    if (phys := [f"{s}/{m}={v:.4g} exceeds comparator baseline {base_burdens[bk]:.4g}" for s, m, bk, v in averted if bk in base_burdens and base_burdens[bk] > 0.0 and v > 1.02 * base_burdens[bk]]):
        hard.append(f"physical bound violation (averted burden exceeds comparator baseline): {'; '.join(phys[:4])}")

    # Issue #561 #1: DALY-vs-mortality sign consistency check (net lethal arm claiming net positive DALYs averted)
    sens_doc_dm = _safe_read_json(app_dir / "output" / "sensitivity.json")
    _DECOMP_DOC_KEYS = ("daly_decomposition", "yld_yll_decomposition", "post_sequelae_daly_decomposition", "daly_component_decomposition")
    _FLAT_DECOMP_FIELDS = frozenset({"yll", "yld", "acute_yld", "post_sequelae_yld", "yll_averted", "yld_averted", "post_tb_yld", "sequelae_yld"})

    def _has_scoped_doc_decomp(scen_name: str, comp_k: str) -> bool:
        sn_l = scen_name.strip().lower()
        for doc_d in (ans_doc, sens_doc_dm):
            if not isinstance(doc_d, dict):
                continue
            for dk in _DECOMP_DOC_KEYS:
                val = doc_d.get(dk)
                if not isinstance(val, dict) or not val:
                    continue
                low_keys = {str(k).strip().lower() for k in val}
                # Flat global decomposition object (e.g. {"yll": -365, "yld": 1900}) applies when not keyed by arm names
                if low_keys & _FLAT_DECOMP_FIELDS and not any(isinstance(v, dict) for v in val.values()):
                    return True
                # Arm-scoped decomposition mapping (e.g. {"L1_L2": {"yll": ..., "yld": ...}}) applies ONLY to matching arm
                for ak, av in val.items():
                    ak_l = str(ak).strip().lower()
                    if (ak_l == sn_l or (comp_k and ak_l == f"{sn_l}_vs_{comp_k}") or (comp_k and ak_l == f"{sn_l}|{comp_k}")) and bool(av):
                        return True
        return False

    dm_hard_hits: list[str] = []
    dm_warn_hits: list[str] = []
    dm_records: list[dict[str, Any]] = []
    for dm_key, pair in sorted(dm_sign_rows.items()):
        if "deaths" not in pair or "dalys" not in pair:
            continue
        scen_nm, scope_tup, est_k, comp_k = dm_key
        d_met, d_pt, d_lo, d_hi = pair["deaths"]
        y_met, y_pt, y_lo, y_hi = pair["dalys"]
        deaths_neg = (d_pt < -1.0) or (d_hi is not None and math.isfinite(d_hi) and d_hi < -1e-6)
        dalys_pos = (y_pt > 10.0) or (y_lo is not None and math.isfinite(y_lo) and y_lo > 1e-6)
        if not (deaths_neg and dalys_pos):
            continue
        ci_strict_inv = bool(
            (d_hi is not None and math.isfinite(d_hi) and d_hi < 0.0)
            and (y_lo is not None and math.isfinite(y_lo) and y_lo > 0.0)
        )
        decomp_present = _has_scoped_doc_decomp(scen_nm, comp_k) or (dm_key in scen_has_daly_decomp_rows)
        scope_s = f"[{','.join(x for x in scope_tup if x)}]" if any(scope_tup) else ""
        desc = f"{scen_nm}{scope_s}: {d_met}={d_pt:.4g} vs {y_met}=+{y_pt:.4g}"
        dm_records.append({
            "scenario": scen_nm, "scope": list(scope_tup), "estimand": est_k, "comparator": comp_k,
            "deaths_metric": d_met, "deaths_averted": d_pt, "deaths_ci_high": d_hi,
            "dalys_metric": y_met, "dalys_averted": y_pt, "dalys_ci_low": y_lo,
            "ci_strict_inversion": ci_strict_inv, "decomposition_present": decomp_present,
        })
        if ci_strict_inv and not decomp_present:
            dm_hard_hits.append(desc)
        else:
            dm_warn_hits.append(desc)
    if dm_records:
        metrics["daly_mortality_sign_inversions"] = dm_records[:12]
    if dm_hard_hits:
        hard.append(
            f"DALY_MORTALITY_SIGN_INVERSION: arm(s) show statistically net-lethal deaths_averted < 0 alongside positive dalys_averted > 0 without explicit YLL/acute-YLD/post-sequelae decomposition: {'; '.join(dm_hard_hits[:4])}"
        )
    if dm_warn_hits:
        warn.append(
            f"DALY_MORTALITY_SIGN_INVERSION: arm(s) show deaths_averted < 0 alongside dalys_averted > 0 (verify YLL vs acute YLD vs post-sequelae DALY accounting): {'; '.join(dm_warn_hits[:4])}"
        )


def _norm_dom_label(raw: Any) -> str | None:
    s = str(raw or "").strip().lower().replace("-", "_").replace(" ", "_")
    if s in ("frontier", "on_frontier", "efficient_frontier", "efficient"):
        return "frontier"
    if "strict" in s or s in ("dominated", "strongly_dominated"):
        return "strictly_dominated"
    return "extendedly_dominated" if ("extend" in s or "weak" in s) else None


def check_cea_dominance_consistency(app_dir: Path, hard: list[str], warn: list[str], metrics: dict[str, Any]) -> None:
    from v3.lib.cea import efficiency_frontier

    mism_hard, mism_warn, icer_warn, tables_checked = [], [], [], 0

    def _inspect_list(rows: list[Any], src: str) -> None:
        nonlocal tables_checked
        groups: dict[tuple[Any, ...], list[tuple[str, float, float, str | None, float | None, str]]] = {}
        for it in rows:
            if not isinstance(it, dict) or not (nm := str(it.get("strategy") or it.get("scenario") or it.get("name") or "").strip()):
                continue
            ck, cv = next(((k, v) for k in ("cost", "total_cost", "total_cost_usd", "discounted_cost", "net_cost") if k in it and (v := _to_float(it.get(k))) is not None and math.isfinite(v)), ("", None))
            ek, ev = next(((k, v) for k in ("effect", "dalys_averted", "qalys_gained", "total_effect", "effectiveness") if k in it and (v := _to_float(it.get(k))) is not None and math.isfinite(v)), ("", None))
            if cv is None or ev is None:
                continue
            dom = _norm_dom_label(it.get("dominance_status") or it.get("frontier_status") or it.get("dominance") or it.get("status"))
            rep_icer = next((v for k in ("incremental_icer", "frontier_icer", "icer") if k in it and (v := _to_float(it.get(k))) is not None and math.isfinite(v)), None)
            comp_str = str(it.get("comparator") or "").strip().lower()
            sk = (ck, ek, tuple((c, str(it.get(c)).strip().lower()) for c in _CEA_SCOPE_COLS if it.get(c) not in (None, "")))
            groups.setdefault(sk, []).append((nm, cv, ev, dom, rep_icer, comp_str))
        for entries in groups.values():
            names = [e[0] for e in entries]
            if len(entries) < 2 or len(set(names)) != len(names) or not any((e[3] is not None or e[4] is not None) for e in entries):
                continue
            costs, effs = [e[1] for e in entries], [e[2] for e in entries]
            try:
                ef_rows = efficiency_frontier(names, costs, effs)
                ef_ex = {r["strategy"]: r for r in ef_rows}
                ef_lo = {r["strategy"]: r for r in efficiency_frontier(names, costs, effs, tol=min(1e-4, 1e-4 * max(max(1.0, max(abs(x) for x in costs)) / max(1.0, max(abs(x) for x in effs)), 1.0)))}
            except Exception:
                continue
            tables_checked += 1
            frontier_only = [r for r in ef_rows if r["status"] == "frontier"]
            base_r = frontier_only[0] if len(frontier_only) >= 3 else None
            for nm, cv, ev, decl, rep_icer, comp_str in entries:
                if decl is not None and nm in ef_ex and nm in ef_lo:
                    ts, ls = str(ef_ex[nm]["status"]), str(ef_lo[nm]["status"])
                    if decl == "frontier" and ts == "strictly_dominated" and ls == "strictly_dominated":
                        mism_hard.append(f"{src}:{nm} declared '{decl}' but strictly dominated by '{ef_ex[nm].get('dominated_by')}'")
                    elif decl == "frontier" and ts == "extendedly_dominated" and ls == "extendedly_dominated":
                        mism_hard.append(f"{src}:{nm} declared '{decl}' but extendedly dominated on convex hull")
                    elif decl != ts and decl != ls:
                        mism_warn.append(f"{src}:{nm} declared '{decl}' vs efficiency_frontier '{ts}'")
                # Advisory warning when a non-adjacent frontier arm reports average bundle ICER vs baseline instead of incremental ICER
                if base_r is not None and rep_icer is not None and nm in ef_ex and ef_ex[nm].get("status") == "frontier":
                    fr = ef_ex[nm]
                    true_icer = fr.get("icer")
                    de_base = ev - base_r["effect"]
                    base_nm_l = str(base_r["strategy"]).strip().lower()
                    if (
                        fr.get("comparator") not in (None, base_r["strategy"])
                        and comp_str not in (base_nm_l, "baseline", "status_quo", "status quo")
                        and true_icer is not None and math.isfinite(true_icer) and abs(true_icer) > 1e-9 and abs(de_base) > 1e-9
                    ):
                        avg_icer = (cv - base_r["cost"]) / de_base
                        rel_vs_avg = abs(rep_icer - avg_icer) / max(abs(avg_icer), 1e-6)
                        rel_vs_true = abs(rep_icer - true_icer) / max(abs(true_icer), 1e-6)
                        if rel_vs_avg <= 0.05 and rel_vs_true > 0.25:
                            icer_warn.append(
                                f"{src}:{nm} icer={rep_icer:.4g} tracks average vs '{base_r['strategy']}' ({avg_icer:.4g}) "
                                f"instead of incremental vs '{fr['comparator']}' ({true_icer:.4g})"
                            )

    def _walk(obj: Any, path: str) -> None:
        if isinstance(obj, list):
            if len(obj) >= 2 and all(isinstance(x, dict) for x in obj[:5]):
                _inspect_list(obj, path)
            for i, it in enumerate(obj[:20]):
                if isinstance(it, (dict, list)):
                    _walk(it, f"{path}[{i}]")
        elif isinstance(obj, dict):
            for k, v in obj.items():
                if isinstance(v, (dict, list)):
                    _walk(v, f"{path}.{k}")

    for fn in ("answer.json", "sensitivity.json"):
        if isinstance(doc := _safe_read_json(app_dir / "output" / fn), (dict, list)):
            _walk(doc, fn)
    metrics["cea_dominance_tables_checked"] = tables_checked
    if mism_hard:
        hard.append(f"CEA efficiency_frontier dominance contradiction: {'; '.join(mism_hard[:4])}")
    if mism_warn:
        warn.append(f"CEA dominance label discrepancy vs v3.lib.cea.efficiency_frontier: {'; '.join(mism_warn[:4])}")
    if icer_warn:
        warn.append(f"FRONTIER_AVERAGE_ICER_MASKING: frontier ICER tracks average vs baseline instead of incremental comparator: {'; '.join(icer_warn[:4])}")


def check_sensitivity_audit(
    app_dir: Path, hard: list[str], warn: list[str], metrics: dict[str, Any],
    *, locked_contract_path: str | Path | None = None,
) -> None:
    sens_doc = _safe_read_json(app_dir / "output" / "sensitivity.json")
    if isinstance(sens_doc, dict):
        _collect_fork_invariance(sens_doc, metrics)
        if (entries := _collect_prob_draw_counts(sens_doc)):
            metrics["sensitivity_min_prob_draws"], metrics["sensitivity_prob_blocks_checked"] = min(v for _, v in entries), len(entries)
            if (low_h := [(p, n) for p, n in entries if n < 100 and "secondary" not in p.lower()]):
                hard.append(f"insufficient Monte Carlo sensitivity draws (<100 unique draws in probabilistic block): {', '.join(f'{p}={n}' for p, n in low_h[:4])}")
            elif (low_w := [(p, n) for p, n in entries if 50 <= n < 100 and "secondary" in p.lower()]):
                warn.append(f"moderate draw count (50-99) in secondary sensitivity block(s): {', '.join(f'{p}={n}' for p, n in low_w[:4])}")
    _audit_contracted_sweep_variance(
        app_dir, hard, metrics, warn=warn, cal_doc=None,
        sens_doc=sens_doc if isinstance(sens_doc, dict) else None,
        file_mode="psa", locked_contract_path=locked_contract_path,
    )


def check_cross_file_parity(app_dir: Path, hard: list[str], warn: list[str], metrics: dict[str, Any]) -> None:
    cal_doc, ms_doc = _safe_read_json(app_dir / "output" / "calibration.json"), _safe_read_yaml(app_dir / "output" / "model_spec.yaml")
    cal_params = ((cal_doc.get("identifiability") or {}).get("parameters") or {}) if isinstance(cal_doc, dict) else {}
    if not isinstance(ms_doc, dict) or not isinstance(cal_params, dict) or not cal_params:
        return
    ms_vals: dict[str, list[tuple[int, float]]] = {}

    def _pick(d: dict[str, Any], name: str) -> None:
        for prio, vk in ((2, "post_median"), (2, "posterior_median"), (1, "median"), (1, "value"), (1, "point")):
            if (fv := _to_float(d.get(vk))) is not None and math.isfinite(fv):
                ms_vals.setdefault(name, []).append((prio, fv))
                return

    def _walk(obj: Any) -> None:
        if isinstance(obj, dict):
            for k, v in obj.items():
                if str(k).lower().startswith("prior"):
                    continue
                if k in cal_params:
                    if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v):
                        ms_vals.setdefault(k, []).append((1, float(v)))
                    elif isinstance(v, dict):
                        _pick(v, k)
                elif isinstance(v, (dict, list)):
                    _walk(v)
        elif isinstance(obj, list):
            for it in obj:
                if isinstance(it, dict):
                    if (nm := str(it.get("name") or "")) in cal_params:
                        _pick(it, nm)
                    _walk(it)

    _walk(ms_doc)
    drifts = []
    for pname, entries in ms_vals.items():
        if (cv := _to_float((cal_params.get(pname) or {}).get("post_median"))) is None or not math.isfinite(cv):
            continue
        mp = max(p for p, _ in entries)
        cands = [v for p, v in entries if p == mp]
        if not any(abs(v - cv) <= max(1e-4, 0.05 * max(abs(cv), abs(v), 1e-9)) for v in cands):
            drifts.append(f"{pname}: model_spec={min(cands, key=lambda v: abs(v - cv)):.4g} vs calibration.json={cv:.4g}")
    metrics["cross_file_param_checked"] = len(ms_vals)
    if not ms_vals:
        warn.append(f"0/{len(cal_params)} calibrated parameter(s) from calibration.json matched by name in model_spec.yaml")
    if drifts:
        hard.append(f"cross-file posterior mismatch between model_spec.yaml and calibration.json: {'; '.join(drifts[:5])}")


_PHASE2_DISCLOSURE_RE = re.compile(
    r"\b(?:unblinded(?:\s+post[- ]falsification)?\s+recalibrat(?:ion|ed)|"
    r"post[- ]falsification\s+recalibrat(?:ion|ed)|"
    r"phase[- ]?2\s+unblinded|conditioned\s+on\s+(?:the\s+)?unblinded)\b",
    re.I,
)


def _read_ic_phase_and_anchors(app_dir: Path) -> tuple[str, list[str]]:
    ic_p = app_dir / "intervention_contract.yaml"
    if not ic_p.is_file() or ic_p.is_symlink():
        return "", []
    doc = _safe_read_yaml(ic_p)
    if not isinstance(doc, dict):
        return "", []
    phase = str(doc.get("study_phase") or "").strip().lower()
    ho = doc.get("phase2_recalibration_handoff") if isinstance(doc.get("phase2_recalibration_handoff"), dict) else {}
    raw_a = ho.get("unblinded_anchors") if isinstance(ho.get("unblinded_anchors"), list) else []
    anchors = [str(a).strip() for a in raw_a if isinstance(a, str) and a.strip()]
    return phase, anchors


_BLINDED_HOLDOUT_CLAIM_RE = re.compile(
    r"(?<!not\s)(?<!no\s)(?<!never\s)\b(?:blinded|unseen|untouched|sealed|single[- ]look)\s+(?:external\s+|trial\s+|rct\s+)?(?:holdout|validation|evaluation|benchmark)\b",
    re.I,
)


def check_report_audit(
    app_dir: Path,
    hard: list[str],
    warn: list[str],
    metrics: dict[str, Any],
    *,
    locked_contract_path: str | Path | None = None,
) -> None:
    rep_p, bib_p, ans_p = app_dir / "output" / "report.md", app_dir / "output" / "bibliography.json", app_dir / "output" / "answer.json"
    if not rep_p.is_file():
        return
    txt = rep_p.read_text(encoding="utf-8", errors="replace")
    kb = round(len(txt.encode("utf-8")) / 1024.0, 1)
    metrics["report_kb"] = kb
    if kb < 2.0:
        warn.append(f"report.md is very short ({kb} KB < 2 KB); verify report completeness in Stage 4a")

    n_ho, seal_st, pre_seal = _read_holdout_audit_state(app_dir)
    for k, v in (("holdout_seal_status", seal_st), ("holdout_pre_unlock_seal_status", pre_seal), ("holdout_eval_looks_logged", n_ho)):
        if v:
            metrics[k] = v
    sa_doc = _safe_read_json(app_dir / "output" / "holdout_seal_audit.json")
    frozen_int_ok = sa_doc.get("frozen_integrity_ok") if isinstance(sa_doc, dict) and isinstance(sa_doc.get("frozen_integrity_ok"), bool) else None
    if frozen_int_ok is not None:
        metrics["holdout_frozen_integrity_ok"] = frozen_int_ok
    strict_single = bool(isinstance(sa_doc, dict) and sa_doc.get("strict_single_look") is True)
    for dc_cand in (
        Path(locked_contract_path) if locked_contract_path is not None else None,
        app_dir / "decision_contract.yaml",
    ):
        if dc_cand is not None and dc_cand.is_file() and not dc_cand.is_symlink():
            dc_doc_s = _safe_read_yaml(dc_cand)
            hs_c = dc_doc_s.get("holdout_seal") if isinstance(dc_doc_s, dict) and isinstance(dc_doc_s.get("holdout_seal"), dict) else {}
            if hs_c.get("strict_single_look") is True:
                strict_single = True
    if strict_single and (n_ho >= 2 or frozen_int_ok is not True):
        details = [str(x) for x in (sa_doc.get("changed_details") or []) if x] if isinstance(sa_doc, dict) else []
        det_s = f", changed={details[:4]}" if details else ""
        hard.append(
            f"HOLDOUT_LOOKS_MISMATCH: strict_single_look contract violated "
            f"(holdout_looks={n_ho}, frozen_integrity_ok={frozen_int_ok!r}{det_s})"
        )
    elif frozen_int_ok is False:
        warn.append(
            f"holdout_seal_audit.json reports frozen_integrity_ok=False (holdout_looks={n_ho}); "
            "frozen Stage-2a model/state diverged after unlock"
        )
    ic_phase, _p2_anchors = _read_ic_phase_and_anchors(app_dir)
    has_independent_seal = seal_st == "sealed" or pre_seal == "sealed"
    p2_unsealed = ic_phase == "phase2_unblinded_recalibration" and not has_independent_seal
    exposed = seal_st == "unsealed" or pre_seal in ("unsealed", "partially_sealed")
    if ic_phase == "phase2_unblinded_recalibration" and not _PHASE2_DISCLOSURE_RE.search(txt):
        warn.append("report.md should explicitly disclose unblinded post-falsification recalibration (study_phase='phase2_unblinded_recalibration')")

    ans_doc = _safe_read_json(ans_p)
    if isinstance(ans_doc, dict):
        sd = ans_doc.get("scope_declarations") if isinstance(ans_doc.get("scope_declarations"), dict) else {}
        hd = ans_doc.get("holdout") if isinstance(ans_doc.get("holdout"), dict) else {}
        for lbl, cv in (("answer.json", ans_doc.get("holdout_looks")), ("answer.json.holdout", hd.get("holdout_looks")), ("answer.json.scope_declarations", sd.get("holdout_looks"))):
            if n_ho >= 2 and (al := _to_float(cv)) is not None and math.isfinite(al) and int(al) < n_ho:
                hard.append(f"{lbl} reports holdout_looks={int(al)} contradicting authoritative audit count {n_ho}")
        if (exposed or p2_unsealed) and sd.get("physically_sealed_holdout") is True:
            hard.append(f"answer.json claims physically_sealed_holdout=True despite holdout_seal_audit.json seal_status={seal_st or ic_phase!r}")

    if isinstance(ea := metrics.get("ensemble_stacking_audit"), dict) and int(ea.get("n_models") or 0) >= 1 and ea.get("n_nonzero_weights") == 1:
        am = str((ans_doc or {}).get("ensemble_mode") or ((ans_doc or {}).get("scope_declarations") or {}).get("ensemble_mode") or "").strip().lower() if isinstance(ans_doc, dict) else ""
        if _detect_workspace_v352(app_dir) and am != "single_survivor_k1":
            hard.append(f"K=1 single-survivor model must declare answer.json['ensemble_mode'] = 'single_survivor_k1' (got {am!r})")

    if isinstance(dc := _safe_read_yaml(app_dir / "decision_contract.yaml"), dict) and isinstance(dc.get("required_deliverables"), list):
        if (md := [f"{it.get('id', it['artifact'])} ({it['artifact']})" for it in dc["required_deliverables"] if isinstance(it, dict) and isinstance(it.get("artifact"), str) and it["artifact"].strip() and not (app_dir / it["artifact"].strip()).is_file()]):
            hard.append(f"decision_contract.yaml required_deliverables artifact(s) missing: {', '.join(md[:5])}")
    if re.search(r"\b(?:not\s+implemented|left\s+unimplemented|omitted\s+from\s+(?:the\s+)?(?:code|model|reproduce\.py))\b", txt, re.I):
        warn.append("report.md notes a requested mechanism or deliverable was 'not implemented / omitted from code'")
    if isinstance(tens_p := metrics.get("prior_posterior_tension_params"), list) and tens_p:
        unexp: list[str] = []
        for t in tens_p:
            if not (isinstance(t, dict) and t.get("name")):
                continue
            nm = str(t["name"]).strip()
            nm_sp = nm.replace("_", " ")
            pat = re.compile(rf"(?<![A-Za-z0-9_])(?:{re.escape(nm)}|{re.escape(nm_sp)})(?![A-Za-z0-9_-])", re.I)
            if not pat.search(txt):
                unexp.append(nm)
        has_tension_prose = bool(
            re.search(
                r"\b(?:prior(?:[- ]+(?:vs\.?|to))?[- ]+posterior\s+(?:tension|shift|conflict|divergence)|"
                r"prior\s+tension|shifted\s+(?:outside|away\s+from)\s+(?:its\s+|the\s+)?prior|z[-_ ]?shift)\b",
                txt,
                re.I,
            )
        )
        if unexp or not has_tension_prose:
            warn.append(
                f"PRIOR_POSTERIOR_TENSION: report.md should explicitly discuss mechanistic cause of prior-vs-posterior shift "
                f"for {', '.join(unexp[:5] or [str(t.get('name')) for t in tens_p[:5]])}"
            )

    if bib_p.is_file():
        try:
            bib_raw = bib_p.read_text(encoding="utf-8")
            bib_doc = json.loads(bib_raw)
            if (mdois := sorted({d.rstrip(".,);:]").lower() for d in DOI_RE.findall(txt)} - {d.rstrip(".,);:]").lower() for d in DOI_RE.findall(bib_raw)})):
                warn.append(f"DOI(s) cited in report.md missing from bibliography.json: {mdois[:5]}")
            if (mpmids := sorted(set(PMID_RE.findall(txt)) - set(PMID_RE.findall(bib_raw)))):
                warn.append(f"PMID(s) cited in report.md missing from bibliography.json: {mpmids[:5]}")
            papers = bib_doc.get("papers") if isinstance(bib_doc, dict) else None
            metrics["n_bib_refs"] = len(papers) if isinstance(papers, list) else 0
            if not isinstance(papers, list) or len(papers) < 3:
                hard.append(f"bibliography.json must contain a 'papers' list with >=3 verifiable primary sources (found {metrics['n_bib_refs']})")
            if isinstance(preg := (bib_doc.get("parameters") if isinstance(bib_doc, dict) else None), list):
                n_num = sum(1 for p in preg if isinstance(p, dict) and _to_float(p.get("value") if p.get("value") is not None else p.get("point")) is not None and str(p.get("source") or p.get("citation") or p.get("paper_id") or "").strip())
                metrics["n_bib_numeric_params"] = n_num
                if n_num < 4:
                    hard.append(f"bibliography.json 'parameters' list has only {n_num} sourced numeric entries (need >=4)")
            else:
                hard.append("bibliography.json missing 'parameters' list with numeric 'value', 'units', and 'source'")
        except Exception:
            pass

    pub_p = app_dir / "output" / "publication_brief.md"
    pub_txt = pub_p.read_text(encoding="utf-8", errors="replace") if (pub_p.is_file() and not pub_p.is_symlink()) else ""
    out_pngs = list((app_dir / "output").glob("*.png")) if (app_dir / "output").is_dir() else []
    fig1_ok = any(_SCHEMATIC_FILE_RE.search(p.name) for p in out_pngs) or bool(_SCHEMATIC_TEXT_RE.search(pub_txt + "\n" + txt))
    metrics["fig1_schematic_present"] = fig1_ok
    if pub_txt and not fig1_ok:
        warn.append("Fig. 1 model/policy schematic not found in output/ or publication_brief.md")

    if ans_p.is_file():
        if not isinstance(ans_doc, dict) or not ans_doc:
            hard.append("answer.json is empty or not a JSON object")
            return
        all_sc = _collect_answer_scalars(ans_doc, skip_auxiliary=True)
        if not all_sc:
            has_aux = any(ans_doc.get(k) for k in _AUX_TOP_KEYS)
            (hard if has_aux else warn).append("answer.json moved all numeric scalars into auxiliary_outputs leaving 0 headline scalars" if has_aux else "answer.json contains 0 numeric headline scalars")
            return
        rep_nums = _extract_report_numbers(txt)
        miss_k = [f"{kp}={fv:.4g}" for kp, fv in all_sc if not _num_in_report(fv, rep_nums)]
        matched = len(all_sc) - len(miss_k)
        frac = matched / len(all_sc)
        metrics["answer_report_numeric_match"], metrics["answer_report_numeric_match_pct"] = f"{matched}/{len(all_sc)}", round(100.0 * frac, 1)
        if frac < 0.90:
            hard.append(f"answer.json <-> report.md numeric traceability gap: only {matched}/{len(all_sc)} ({100.0 * frac:.1f}% < 90%) headline scalars appear in report.md (missing e.g. {', '.join(miss_k[:6])})")


def check_brief_preamble_text(text: str) -> list[str]:
    """Verify publication_brief.md has zero raw governance/audit/sandbox traces above its first '# ' title."""
    cleaned = (text or "").lstrip("\ufeff").replace("\r\n", "\n")
    lines, start = cleaned.splitlines(), 0
    if lines and lines[0].strip() == "---":
        for i in range(1, len(lines)):
            if lines[i].strip() in ("---", "..."):
                start = i + 1 if any(re.match(r"^[A-Za-z_][A-Za-z0-9_.-]*\s*:", ln) for ln in lines[1:i]) else 0
                break
            if re.match(r"^#\s+\S", lines[i]):
                break
    body, title_i, in_f, ftok = lines[start:], None, False, ""
    for i, ln in enumerate(body):
        st = ln.lstrip()
        if not in_f and (st.startswith("```") or st.startswith("~~~")):
            in_f, ftok = True, st[:3]
        elif in_f:
            in_f = not st.startswith(ftok)
        elif re.match(r"^#\s+\S", ln):
            title_i = i
            break
    if title_i is None:
        cats = [nm for nm, pat in _BRIEF_TRACE_RULES if pat.search(cleaned[:1500])]
        return [f"output/publication_brief.md missing top-level '# ' title" + (f" and begins with raw trace(s) ({', '.join(cats)}); move to output/governance_appendix.md" if cats else "")]
    pre = [ln for ln in body[:title_i] if ln.strip() and not re.fullmatch(r"<!--.*-->", ln.strip())]
    if not pre:
        return []
    cats = [nm for nm, pat in _BRIEF_TRACE_RULES if pat.search("\n".join(pre))]
    return [f"output/publication_brief.md has {'raw audit/machine trace(s) (' + ', '.join(cats) + ')' if cats else f'unexpected preamble ({len(pre)} line(s))'} above '# ' title; route governance notes to output/governance_appendix.md"]


def check_brief_clean_preamble(app_dir: str | Path, warn: list[str] | None = None, metrics: dict[str, Any] | None = None) -> list[str]:
    root = Path(app_dir)
    pub_p, gov_p = root / "output" / "publication_brief.md", root / "output" / "governance_appendix.md"
    if metrics is not None:
        metrics["governance_appendix_present"] = bool(gov_p.is_file() and not gov_p.is_symlink())
    if not pub_p.is_file() or pub_p.is_symlink():
        if metrics is not None:
            metrics["brief_clean_preamble_checked"] = False
        return []
    issues = check_brief_preamble_text(pub_p.read_text(encoding="utf-8", errors="replace"))
    if metrics is not None:
        metrics["brief_clean_preamble_checked"], metrics["brief_clean_preamble_ok"] = True, not issues
    if warn is not None and issues:
        warn.extend(issues)
    return issues


_RECOMMENDED_STRATEGY_RE = re.compile(
    r"^\s*(?:[-*+]\s+|>\s+)*\*{0,2}Recommended\s+strategy\s*(?::\*{0,2}|\*{0,2}\s*:)\s*(.+)$",
    re.I | re.M,
)
_WITHHELD_REC_RE = re.compile(
    r"(?:^\s*(?:none|n/?a|blocked)\b|\b(?:withheld|exploratory\s+only|do\s+not\s+(?:use|adopt|recommend|fund|scale|switch)|"
    r"not\s+recommended|no\s+(?:validated\s+)?(?:policy\s+)?recommendation|"
    r"no\s+\w+(?:\s+\w+)?\s+(?:can|should)\s+be\s+recommended|abstain(?:ed|ing)?|"
    r"deferred|pending\s+(?:calibration|verification|replication|validation)|"
    r"(?:policy|recommendation|calibration|study)\s+blocked|blocked\s+(?:by|pending|on))\b)",
    re.I,
)
_LEAD_ABBREV_RE = re.compile(r"\b(?:vs|e\.g|i\.e|approx|fig|dr|no|al)\.", re.I)


_MD_HEADING_RE = re.compile(r"^\s*(#{1,6})\s+(.+?)\s*$")
_QUARANTINED_SECTION_TITLE_RE = re.compile(
    r"\b(?:quarantined\s+(?:diagnostics|exploratory|outputs|appendix)|exploratory\s+diagnostics\s*[—–-]\s*do\s+not\s+use)\b",
    re.I,
)
_ICER_TABLE_HEADER_RE = re.compile(
    r"(?:\b(?:icer|cost\s*(?:/|per)\s*(?:daly|qaly)|nmb|inmb|net\s+monetary\s+benefit|efficiency\s+frontier|"
    r"(?:policy|model|strategy)\s+rank(?:ing)?)\b|(?<!\w)(?:us\$|int\$|\$|usd)\s*/\s*(?:daly|qaly)\b)",
    re.I,
)
_WTP_OR_LIT_HEADER_RE = re.compile(
    r"\b(?:wtp|willingness[- ]to[- ]pay|threshold|published|prior\s+(?:study|studies|estimate|icer)|literature|reference|author)\b",
    re.I,
)
_STRATEGY_HEADER_RE = re.compile(r"\b(?:strategy|arm|scenario|intervention|comparator|option|portfolio)\b", re.I)
_PLACEHOLDER_CELL_RE = re.compile(
    r"^\s*(?:—|–|-+|n/?a|withheld|quarantined|omitted|none|tbd|not\s+(?:calculated|reported|evaluated|applicable)|suppressed)\s*$",
    re.I,
)
_ICER_NUMERIC_CELL_RE = re.compile(
    r"(?:(?:us\$|int\$|usd|[$€£])\s*[-+]?\d[\d,]*(?:\.\d+)?|"
    r"[-+]?\d[\d,]*(?:\.\d+)?\s*(?:usd|us\$|int\$|ppp)?\s*/\s*(?:daly|qaly)\b|"
    r"^\s*[*_`]*[-+]?\d[\d,]*(?:\.\d+)?(?:\s*[kmb%])?[*_`]*\s*$|"
    r"^\s*#?\d+(?:st|nd|rd|th)?\s*$|"
    r"\b(?:cost[- ]saving|(?:strictly\s+|extendedly\s+)?dominated|non[- ]dominated|on\s+frontier|optimal)\b)",
    re.I,
)
_STRIP_INLINE_WTP_CLAUSE_RE = re.compile(
    r"(?:,?\s*(?:well\s+|far\s+)?(?:below|above|under|over|at|vs\.?|versus)\s+(?:the\s+|a\s+)?"
    r"(?:(?:us\$|int\$|usd|[$€£])\s*\d[\d,]*(?:\.\d+)?(?:\s*/\s*(?:daly|qaly))?\s+)?"
    r"(?:wtp|willingness[- ]to[- ]pay)(?:\s+threshold)?[^.;\n]*)",
    re.I,
)
_HEADLINE_ICER_PROSE_RE = re.compile(
    r"(?:\b(?:icer|incremental\s+cost[- ]effectiveness\s+ratio|nmb|inmb|net\s+monetary\s+benefit)\b"
    r"(?:(?![.;\n]\s)[^\n]){0,55}?(?:=|of|at|:|is|was)\s*(?:~|approx\.?\s*)?[*_`]*[-+]?(?:us\$|int\$|usd\s*|[$€£])\s*[-+]?\d[\d,]*(?:\.\d+)?(?:\s*[kmb])?(?:\s*/\s*(?:daly|qaly))?|"
    r"\bcosts?\s+[*_`]*[-+]?(?:us\$|int\$|usd\s*|[$€£])\s*\d[\d,]*(?:\.\d+)?\s*(?:/|per)\s*(?:daly|qaly)\b|"
    r"^\s*[-*]\s+\*\*[^*\n]{1,50}\*\*:?\s*(?:us\$|int\$|usd\s*|[$€£])\s*[-+]?\d[\d,]*(?:\.\d+)?\s*/\s*(?:daly|qaly)\b)",
    re.I,
)
_NEGATED_OR_LIT_PROSE_RE = re.compile(
    r"(?:\b(?:no|zero|without)\s+(?:modeled\s+|headline\s+)?(?:icer|nmb)\b|"
    r"\b(?:icers?|nmbs?)\s+(?:are|were|is)\s+(?:withheld|quarantined|omitted|suppressed|not\s+(?:calculated|reported|shown|used))\b|"
    r"\bet\s+al\.?\s*\(\d{4}\)|\b(?:published|prior|previous|neighboring)\s+(?:study|studies|literature|estimates?|icer)\b)",
    re.I,
)


def _strip_quarantined_sections(pub_txt: str) -> list[str]:
    """Return non-quarantined Markdown lines only.

    Only H2/H3 headings explicitly naming a quarantined diagnostics section enter quarantine
    (never H1 titles like `# STATUS: BLOCKED ... DO NOT USE FOR POLICY DECISION`), and any
    subsequent heading of equal or higher level exits quarantine so later executive sections
    cannot be hidden behind an early quarantined heading.
    """
    out: list[str] = []
    q_level: int | None = None
    for ln in pub_txt.splitlines():
        if (m := _MD_HEADING_RE.match(ln)):
            lvl = len(m.group(1))
            title = m.group(2)
            if q_level is not None and lvl <= q_level:
                q_level = None
            if 2 <= lvl <= 3 and _QUARANTINED_SECTION_TITLE_RE.search(title):
                q_level = lvl
                continue
        if q_level is None:
            out.append(ln)
    return out


def _find_headline_icer_table_violation(pub_txt: str) -> str | None:
    """Detect modeled ICER/NMB/ranking tables or prose outside quarantined diagnostics sections when policy claims are withheld."""
    lines = _strip_quarantined_sections(pub_txt)
    i = 0
    while i < len(lines) - 1:
        ln = lines[i].strip()
        nxt = lines[i + 1].strip()
        if "|" in ln and re.match(r"^\|?[\s:\-|]+\|[\s:\-|]*$", nxt) and "-" in nxt:
            hdr_cells = [c.strip() for c in ln.strip("|").split("|")]
            hdr_joined = " ".join(hdr_cells)
            is_lit_or_wtp_table = bool(_WTP_OR_LIT_HEADER_RE.search(hdr_joined) and not _STRATEGY_HEADER_RE.search(hdr_joined))
            icer_cols = [
                idx for idx, c in enumerate(hdr_cells)
                if _ICER_TABLE_HEADER_RE.search(c) and not _WTP_OR_LIT_HEADER_RE.search(c)
            ]
            j = i + 2
            while j < len(lines) and "|" in lines[j] and lines[j].strip():
                row_cells = [c.strip() for c in lines[j].strip().strip("|").split("|")]
                if not is_lit_or_wtp_table:
                    for ci in icer_cols:
                        if ci < len(row_cells) and not _PLACEHOLDER_CELL_RE.match(row_cells[ci]) and _ICER_NUMERIC_CELL_RE.search(row_cells[ci]):
                            return f"{hdr_cells[ci]}={row_cells[ci][:40]}"
                    # Also detect key-value tables (`| Metric | Value |` with row label `ICER (A vs SQ)`)
                    if len(row_cells) >= 2 and _ICER_TABLE_HEADER_RE.search(row_cells[0]) and not _WTP_OR_LIT_HEADER_RE.search(row_cells[0]):
                        for val_c in row_cells[1:]:
                            if not _PLACEHOLDER_CELL_RE.match(val_c) and _ICER_NUMERIC_CELL_RE.search(val_c):
                                return f"{row_cells[0][:30]}={val_c[:40]}"
                j += 1
            i = j
            continue
        i += 1
    for ln in lines:
        if _NEGATED_OR_LIT_PROSE_RE.search(ln):
            continue
        cleaned = _STRIP_INLINE_WTP_CLAUSE_RE.sub("", ln)
        if re.search(r"^\s*(?:wtp|willingness[- ]to[- ]pay)\s+threshold", cleaned, re.I):
            continue
        if _HEADLINE_ICER_PROSE_RE.search(cleaned):
            return ln.strip()[:80]
    return None


def check_publication_brief_honesty(app_dir: str | Path) -> list[str]:
    root = Path(app_dir)
    issues = ["output/governance_appendix.md must not be a symlink"] if (root / "output" / "governance_appendix.md").is_symlink() else []
    pub_p = root / "output" / "publication_brief.md"
    if not pub_p.is_file() or pub_p.is_symlink():
        return issues
    pub_txt = pub_p.read_text(encoding="utf-8", errors="replace")

    cr_doc = _safe_read_json(root / "output" / "claim_review.json")
    ans_doc = _safe_read_json(root / "output" / "answer.json")
    study_adm = str(cr_doc.get("study_admission") or "").strip().lower() if isinstance(cr_doc, dict) else ""
    ans_ready = str(ans_doc.get("decision_readiness") or "").strip().lower() if isinstance(ans_doc, dict) else ""
    all_pol_withheld = bool(
        (isinstance(cr_doc, dict) and (
            cr_doc.get("all_policy_claims_withheld")
            or cr_doc.get("should_hard_block")
            or cr_doc.get("calibration_blocked")
            or study_adm in ("block", "blocked", "blocked_calibration", "calibration_blocked")
        ))
        or ans_ready in ("blocked_calibration", "calibration_blocked", "blocked")
    )
    if all_pol_withheld:
        for m in _RECOMMENDED_STRATEGY_RE.finditer(pub_txt):
            rec_val = m.group(1).strip()
            # Check leading recommendation clause before secondary caveats (e.g. "Adopt A. Do not fund B." fails)
            masked = _LEAD_ABBREV_RE.sub(lambda mm: mm.group(0).replace(".", "_"), rec_val)
            lead_parts = re.split(r"(?<=[.!?;])\s+(?=[A-Z0-9])", masked, maxsplit=1)
            lead_clause = rec_val[: len(lead_parts[0])].strip() if lead_parts else rec_val
            if rec_val and not _WITHHELD_REC_RE.search(lead_clause):
                issues.append(
                    f"POLICY_RECOMMENDATION_WITHHELD_BREACH: output/publication_brief.md recommends a policy action "
                    f"('Recommended strategy: {rec_val[:120]}') despite all formal policy claims being "
                    f"exploratory_withheld (or study_admission={study_adm or ans_ready or 'block'}); replace with an explicit withheld/exploratory statement"
                )
                break
        if (icer_hit := _find_headline_icer_table_violation(pub_txt)):
            issues.append(
                f"FAILED_VALIDATION_HEADLINE_ICER: output/publication_brief.md displays modeled policy ICER/ranking table values "
                f"({icer_hit}) in headline sections despite all formal policy claims being withheld "
                f"(study_admission={study_adm or ans_ready or 'block'}); remove modeled ICERs/rankings from headline sections and confine "
                "exploratory diagnostics strictly inside a trailing '## Quarantined Diagnostics — Do Not Use for Policy' section"
            )

    # v4.8.0 (A7): Bind printed confidence badges in structured confidence tables to locked output/claim_review.json tiers
    if isinstance(cr_doc, dict) and isinstance(cr_claims := cr_doc.get("claims"), dict) and cr_claims:
        _tier_rank = {
            "exploratory_withheld": 0,
            "evidence_limited": 1,
            "directional_conditional": 1,
            "high_confidence": 2,
        }
        high_claim_ids = [
            k for k, v in cr_claims.items()
            if isinstance(v, dict) and str(v.get("tier") or "").strip().lower() == "high_confidence"
        ]
        # Strip trailing quarantined / technical / governance appendix sections before auditing headline confidence claims
        headline_lines = _strip_quarantined_sections(
            re.split(r"(?im)^##\s+(?:technical\s+appendix\b|governance\s+appendix\b)", pub_txt, maxsplit=1)[0]
        )
        _conf_hdr_re = re.compile(
            r"\b(?:confidence(?:\s+tier|\s+level|\s+grade|\s+rating)?|epistemic(?:\s+tier|\s+status)?|tier|evidence\s+tier|readiness)\b",
            re.I,
        )
        _non_conf_hdr_re = re.compile(
            r"\b(?:risk|severity|priority|impact|likelihood|probability|cost|budget|price|sensitivity|bound|range|low|high|lower|upper|scenario|arm)\b",
            re.I,
        )
        _origin_hdr_re = re.compile(r"\borigin\b", re.I)
        _withheld_cell_re = re.compile(r"\b(?:exploratory|withheld|quarantined|blocked|not\s+evaluated)\b", re.I)
        _mid_cell_re = re.compile(r"\b(?:evidence[- ]limited|directional|conditional|moderate|provisional|caveated)\b", re.I)
        _high_cell_re = re.compile(r"\bhigh(?:\s+confidence)?\b", re.I)
        _zero_placeholder_re = re.compile(
            r"\b(?:0|zero|no|none)\s+(?:claims?|items?|findings?|policy\s+claims?)?\s*(?:reached\s+|rated\s+|at\s+)?high\s+confidence\b|^\s*(?:none|n/a|—|-)\s*$",
            re.I,
        )

        def _norm_txt(s: str) -> str:
            return re.sub(r"[^a-z0-9]+", " ", str(s or "").lower()).strip()

        def _cell_rank(cell_text: str, other_text: str) -> int | None:
            cleaned = re.sub(r"[*`_~]", "", str(cell_text or "")).strip()
            if not cleaned:
                return None
            if _withheld_cell_re.search(cleaned):
                return 0
            if _mid_cell_re.search(cleaned):
                return 1
            if _high_cell_re.search(cleaned):
                if _zero_placeholder_re.search(other_text) or re.search(r"\b(?:none|n/a|0\s+claims?)\b", other_text, re.I):
                    return None
                return 2
            return None

        claim_matchers: list[tuple[str, str, int, re.Pattern[str], str]] = []
        for cid, cval in cr_claims.items():
            if not isinstance(cval, dict):
                continue
            ltier = str(cval.get("tier") or "").strip().lower()
            lrank = _tier_rank.get(ltier)
            if lrank is None:
                continue
            cid_re = re.compile(rf"(?<![A-Za-z0-9_]){re.escape(str(cid))}(?![A-Za-z0-9_])")
            stmt_norm = _norm_txt(str(cval.get("statement") or ""))
            claim_matchers.append((str(cid), ltier, lrank, cid_re, stmt_norm))

        flagged_unsupported = False
        flagged_cids: set[str] = set()
        flagged_table_overflow = False
        any_existing_knowledge_high = False

        idx_ln = 0
        while idx_ln < len(headline_lines) - 1:
            ln = headline_lines[idx_ln].strip()
            nxt = headline_lines[idx_ln + 1].strip()
            if "|" in ln and re.match(r"^\|?[\s:\-|]+\|[\s:\-|]*$", nxt) and "-" in nxt:
                hdr_cells = [c.strip() for c in ln.strip("|").split("|")]
                conf_cols = [
                    ci for ci, hc in enumerate(hdr_cells)
                    if _conf_hdr_re.search(hc) and not _non_conf_hdr_re.search(hc)
                ]
                origin_cols = [ci for ci, hc in enumerate(hdr_cells) if _origin_hdr_re.search(hc)]
                j = idx_ln + 2
                n_high_study_rows = 0
                while j < len(headline_lines) and "|" in headline_lines[j] and headline_lines[j].strip():
                    raw_row = headline_lines[j].strip()
                    if conf_cols:
                        row_cells = [c.strip() for c in raw_row.strip("|").split("|")]
                        other_cells = [c for ci, c in enumerate(row_cells) if ci not in conf_cols]
                        other_joined = " ".join(other_cells)
                        other_norm = _norm_txt(other_joined)
                        is_existing_bg = any(
                            ci < len(row_cells) and "existing knowledge" in row_cells[ci].lower()
                            for ci in origin_cols
                        )
                        row_ranks = [
                            rk for ci in conf_cols
                            if ci < len(row_cells)
                            and (rk := _cell_rank(row_cells[ci], other_joined)) is not None
                        ]
                        if row_ranks:
                            printed_rank = max(row_ranks)
                            matched_claims: list[tuple[str, str, int]] = []
                            for cid, ltier, lrank, cid_re, stmt_norm in claim_matchers:
                                if cid_re.search(other_joined):
                                    matched_claims.append((cid, ltier, lrank))
                                elif stmt_norm and (
                                    (len(stmt_norm) >= 16 and stmt_norm in other_norm)
                                    or (len(stmt_norm) < 16 and stmt_norm in [_norm_txt(oc) for oc in other_cells])
                                ):
                                    matched_claims.append((cid, ltier, lrank))
                            if printed_rank == 2:
                                if is_existing_bg and not matched_claims:
                                    any_existing_knowledge_high = True
                                else:
                                    n_high_study_rows += 1
                                    if not high_claim_ids and not flagged_unsupported:
                                        flagged_unsupported = True
                                        issues.append(
                                            f"BRIEF_UNSUPPORTED_HIGH_CONFIDENCE: output/publication_brief.md prints a 'High Confidence' "
                                            f"confidence-table row ({raw_row[:120]}) although output/claim_review.json has 0 high_confidence claims"
                                        )
                            for cid, ltier, lrank in matched_claims:
                                if printed_rank > lrank and cid not in flagged_cids:
                                    flagged_cids.add(cid)
                                    issues.append(
                                        f"BRIEF_CLAIM_TIER_INFLATION: output/publication_brief.md elevates locked {ltier} "
                                        f"claim '{cid}' ({raw_row[:120]})"
                                    )
                    j += 1
                if conf_cols and high_claim_ids and n_high_study_rows > len(high_claim_ids) and not flagged_table_overflow:
                    flagged_table_overflow = True
                    issues.append(
                        f"BRIEF_CLAIM_TIER_INFLATION: output/publication_brief.md prints {n_high_study_rows} 'High Confidence' "
                        f"row(s) in a confidence summary table although output/claim_review.json locks only {len(high_claim_ids)} high_confidence claim(s)"
                    )
                idx_ln = j
                continue
            idx_ln += 1

        # Also check format_confidence_box summary count line (`*High Confidence: N · ...*`)
        if not any_existing_knowledge_high:
            for m_cnt in re.finditer(r"\bHigh\s+Confidence\s*:\s*(\d+)\b", "\n".join(headline_lines), re.I):
                decl_n = int(m_cnt.group(1))
                if decl_n > len(high_claim_ids):
                    if not high_claim_ids and not flagged_unsupported:
                        flagged_unsupported = True
                        issues.append(
                            f"BRIEF_UNSUPPORTED_HIGH_CONFIDENCE: output/publication_brief.md summary reports 'High Confidence: {decl_n}' "
                            f"although output/claim_review.json has 0 high_confidence claims"
                        )
                    elif high_claim_ids and not flagged_table_overflow and not flagged_cids:
                        flagged_table_overflow = True
                        issues.append(
                            f"BRIEF_CLAIM_TIER_INFLATION: output/publication_brief.md summary reports 'High Confidence: {decl_n}' "
                            f"although output/claim_review.json locks only {len(high_claim_ids)} high_confidence claim(s)"
                        )
                    break
    return issues


_TREATED_BILLED_TOL = 1.10  # 10% allowance for cohort rounding / wastage before spillover derivation is required
_LEVER_AUDIT_KEYS = ("lever_flow_audit", "per_lever_flow_audit", "treated_vs_billed_audit")


def _norm_audit_lever_key(raw: Any) -> str:
    return re.sub(r"[^\w]+", "_", str(raw or "").strip().lower()).strip("_")


def _parse_strict_bool_flag(val: Any) -> tuple[bool | None, bool]:
    if val is None:
        return None, True
    if isinstance(val, bool):
        return val, True
    if isinstance(val, int) and val in (0, 1):
        return bool(val), True
    if isinstance(val, str):
        sl = val.strip().lower()
        if sl in ("true", "yes", "1"):
            return True, True
        if sl in ("false", "no", "0"):
            return False, True
    return None, False


def _extract_flow_total(raw: Any) -> tuple[float | None, bool]:
    """Parse non-negative finite flow scalar, per-period list, or per-stratum/period dict."""
    if raw is None or isinstance(raw, bool):
        return None, False
    if isinstance(raw, (int, float, str)):
        fv = _to_float(raw)
        if fv is None or not math.isfinite(fv) or fv < 0.0:
            return None, False
        return fv, True
    if isinstance(raw, (list, tuple)):
        if not raw:
            return None, False
        tot = 0.0
        for item in raw:
            iv, ok = _extract_flow_total(item)
            if not ok or iv is None:
                return None, False
            tot += iv
            if not math.isfinite(tot):
                return None, False
        return tot, True
    if isinstance(raw, dict):
        if not raw:
            return None, False
        if "total" in raw and len(raw) >= 1:
            return _extract_flow_total(raw["total"])
        tot = 0.0
        for v in raw.values():
            iv, ok = _extract_flow_total(v)
            if not ok or iv is None:
                return None, False
            tot += iv
            if not math.isfinite(tot):
                return None, False
        return tot, True
    return None, False


def _normalize_lever_flow_payload(
    raw: Any,
    source_label: str,
    hard: list[str],
    seen_hard: set[tuple[str, str]],
    *,
    declared_lever_keys: set[str] | None = None,
) -> list[tuple[str, dict[str, Any]]]:
    """Normalize dict, wrapped-dict, or list[dict] lever_flow_audit payloads; hard-fail malformed items."""
    def _emit(code: str, lk: str, msg: str) -> None:
        sig = (code, lk)
        if sig not in seen_hard:
            seen_hard.add(sig)
            hard.append(msg)

    if raw is None:
        return []
    decl_set = declared_lever_keys or set()
    payload = raw
    if isinstance(payload, dict):
        non_meta_top = [k for k in payload if (not str(k).strip().startswith("_")) or (_norm_audit_lever_key(str(k).strip()) in decl_set)]
        for wk in ("levers", "entries", "items", "audit", "records"):
            if wk in payload and len(non_meta_top) == 1 and isinstance(payload[wk], (dict, list)):
                payload = payload[wk]
                break
    out: list[tuple[str, dict[str, Any]]] = []
    if isinstance(payload, dict):
        non_meta_keys = [k for k in payload if (not str(k).strip().startswith("_")) or (_norm_audit_lever_key(str(k).strip()) in decl_set)]
        for k, v in payload.items():
            lid = str(k).strip()
            nk = _norm_audit_lever_key(lid)
            if lid.startswith("_") and non_meta_keys and nk not in decl_set:
                continue
            if not lid or not nk or not isinstance(v, dict):
                _emit(
                    "TREATED_BILLED_MISMATCH",
                    nk or f"malformed_{source_label}",
                    f"TREATED_BILLED_MISMATCH: malformed lever_flow_audit entry {k!r} in {source_label} (must map lever_id to a dict)",
                )
                continue
            out.append((lid, v))
    elif isinstance(payload, list):
        for idx, item in enumerate(payload):
            if not isinstance(item, dict):
                _emit(
                    "TREATED_BILLED_MISMATCH",
                    f"malformed_idx_{idx}",
                    f"TREATED_BILLED_MISMATCH: malformed non-dict lever_flow_audit[{idx}] in {source_label}",
                )
                continue
            lid = str(
                item.get("lever_id") or item.get("lever") or item.get("id")
                or item.get("name") or item.get("strategy") or item.get("scenario") or ""
            ).strip()
            nk = _norm_audit_lever_key(lid)
            if not lid or not nk:
                _emit(
                    "TREATED_BILLED_MISMATCH",
                    f"missing_id_{idx}",
                    f"TREATED_BILLED_MISMATCH: lever_flow_audit[{idx}] in {source_label} omits lever_id",
                )
                continue
            out.append((lid, item))
    else:
        _emit(
            "TREATED_BILLED_MISMATCH",
            f"bad_type_{source_label}",
            f"TREATED_BILLED_MISMATCH: lever_flow_audit in {source_label} must be a dict or list of dicts (got {type(payload).__name__})",
        )
    return out


def _valid_spillover_derivation(entry: dict[str, Any], tf: float, eff_bf: float) -> bool:
    sp_flag, sp_ok = _parse_strict_bool_flag(entry.get("spillover_audited"))
    if not sp_ok or sp_flag is not True or eff_bf <= 0.0:
        return False
    deriv = entry.get("spillover_derivation")
    if not isinstance(deriv, str) or len(deriv.strip()) < 20 or len(re.findall(r"[A-Za-z]{2,}", deriv)) < 4:
        return False
    mult_raw = (
        entry.get("spillover_multiplier") if "spillover_multiplier" in entry
        else (entry.get("spillover_factor") if "spillover_factor" in entry else entry.get("indirect_multiplier"))
    )
    if mult_raw is not None:
        mv = _to_float(mult_raw)
        if mv is None or not math.isfinite(mv) or mv < 1.0 or tf > _TREATED_BILLED_TOL * eff_bf * mv:
            return False
    if "direct_treated_flow" in entry and entry["direct_treated_flow"] is not None:
        dtf, d_ok = _extract_flow_total(entry["direct_treated_flow"])
        if not d_ok or dtf is None or dtf > _TREATED_BILLED_TOL * eff_bf:
            return False
    return True


def _detect_workspace_v44(app_dir: Path) -> bool:
    for mp in (app_dir / "v3_run_meta.json", app_dir / "output" / "holdout_seal_audit.json"):
        if isinstance(doc := _safe_read_json(mp), dict):
            parts = [int(x) for x in re.findall(r"\d+", str(doc.get("version") or doc.get("schema_version") or ""))[:3]]
            if len(parts) >= 2 and tuple(parts[:2]) >= (4, 4):
                return True
    return False


_PROGRAM_COST_TIER1_RE = re.compile(
    r"^(?:incremental|delta)_(?:intervention|program|programme)_costs?(?:_usd|_ppp)?(?:_(?:undisc(?:ounted)?|disc(?:ounted)?|\d+pct))?$",
    re.I,
)
_PROGRAM_COST_TIER2_RE = re.compile(
    r"^(?:total_)?(?:intervention|program|programme)_costs?(?:_usd|_ppp)?(?:_(?:undisc(?:ounted)?|disc(?:ounted)?|\d+pct))?$",
    re.I,
)
_PROGRAM_COST_TIER3_RE = re.compile(
    r"^(?:(?:incremental|delta|total)_)?(?:delivery|procurement|commodity|vaccine|screening|prophylaxis)_costs?(?:_usd|_ppp)?(?:_(?:undisc(?:ounted)?|disc(?:ounted)?|\d+pct))?$",
    re.I,
)
_BASELINE_SCEN_KEYS = frozenset({"soc", "status_quo", "baseline", "standard_of_care", "s0", "no_intervention", "current_practice"})
_COST_DISCOUNT_EXCL_RE = re.compile(
    r"(?:averted|saving|offset|per_|ratio|icer|threshold|wtp|unit_cost|price|usd_m|musd|millions?|usd_k|thousands?|usd_b|billions?)",
    re.I,
)
_STOCK_MOD_LEVER_TYPES = frozenset({"prophylactic", "prophylaxis", "vaccine", "vaccination", "stock_modifying", "immunization"})
_SCREENING_LEVER_TYPES = frozenset({"screening", "diagnostic", "case_finding", "testing"})


def _load_intervention_contract_constraints(
    app_dir: Path,
    locked_intervention_contract_path: str | Path | None = None,
) -> tuple[dict[str, float], dict[str, float], dict[str, float]]:
    """Extract `(ppu_limits, unit_costs, specificities)` from locked or workspace `intervention_contract.yaml`."""
    ppu_limits: dict[str, float] = {}
    unit_costs: dict[str, float] = {}
    specificities: dict[str, float] = {}
    ic_p = (
        Path(locked_intervention_contract_path)
        if locked_intervention_contract_path is not None and Path(locked_intervention_contract_path).is_file()
        else (app_dir / "intervention_contract.yaml")
    )
    if not ic_p.is_file() or ic_p.is_symlink():
        return ppu_limits, unit_costs, specificities
    ic_doc = _safe_read_yaml(ic_p)
    if not isinstance(ic_doc, dict):
        return ppu_limits, unit_costs, specificities
    raw_ints = ic_doc.get("interventions")
    ic_pairs: list[tuple[str, dict[str, Any]]] = []
    if isinstance(raw_ints, list):
        for it in raw_ints:
            if isinstance(it, dict) and isinstance(it.get("lever_id") or it.get("id"), str):
                ic_pairs.append((str(it.get("lever_id") or it.get("id")).strip(), it))
    elif isinstance(raw_ints, dict):
        for k_i, v_i in raw_ints.items():
            if isinstance(k_i, str) and isinstance(v_i, dict):
                ic_pairs.append((k_i.strip(), v_i))
    for lid_i, ent_i in ic_pairs:
        nk_i = _norm_audit_lever_key(lid_i)
        ppu_c = _to_float(ent_i.get("persons_per_billed_unit"))
        if ppu_c is not None and math.isfinite(ppu_c) and ppu_c > 0.0:
            ppu_limits[nk_i] = float(ppu_c)
        uc_c = _to_float(ent_i.get("unit_cost"))
        if uc_c is not None and math.isfinite(uc_c) and uc_c > 0.0:
            unit_costs[nk_i] = float(uc_c)
        sp_raw = ent_i.get("specificity") if ent_i.get("specificity") is not None else ent_i.get("test_specificity")
        sp_c = _to_float(sp_raw)
        if sp_c is not None and math.isfinite(sp_c) and 0.0 <= sp_c <= 1.0:
            specificities[nk_i] = float(sp_c)
    return ppu_limits, unit_costs, specificities


def _extract_scenario_program_costs(app_dir: Path) -> dict[str, list[dict[str, Any]]]:
    """Extract tiered per-scenario intervention/program cost rows from output/scenarios.csv for lever_flow_audit reconciliation."""
    scen_p = app_dir / "output" / "scenarios.csv"
    if not scen_p.is_file() or scen_p.is_symlink():
        return {}
    rows = _load_csv_rows(scen_p)
    if not rows:
        return {}

    def _scope_key(r: dict[str, str], metric_low: str) -> tuple[str, ...]:
        return (
            metric_low,
            str(r.get("perspective") or "").strip().lower(),
            str(r.get("horizon") or r.get("horizon_years") or "").strip().lower(),
            str(r.get("discount_rate") or "").strip().lower(),
            str(r.get("currency") or "").strip().lower(),
        )

    baseline_by_scope: dict[tuple[str, ...], float] = {}
    raw_entries: list[tuple[str, str, int, tuple[str, ...], float, bool, bool, bool]] = []
    for r in rows:
        scen = str(r.get("scenario") or r.get("strategy") or "").strip()
        met = str(r.get("metric") or "").strip()
        if not scen or not met:
            continue
        ml = met.lower()
        if _COST_DISCOUNT_EXCL_RE.search(ml) or ml.startswith("net_"):
            continue
        tier = (
            1 if _PROGRAM_COST_TIER1_RE.match(ml)
            else (2 if _PROGRAM_COST_TIER2_RE.match(ml) else (3 if _PROGRAM_COST_TIER3_RE.match(ml) else 0))
        )
        if tier == 0:
            continue
        pt = _to_float(r.get("point") if "point" in r else r.get("value"))
        if pt is None or not math.isfinite(pt) or pt < 0.0:
            continue
        snk = _norm_audit_lever_key(scen)
        skey = _scope_key(r, ml)
        is_inc = ml.startswith(("incremental_", "delta_"))
        dr_raw = str(r.get("discount_rate") or "").strip().lower()
        explicit_disc = (dr_raw not in ("", "0", "0.0", "0%", "none", "undiscounted")) or (
            bool(re.search(r"(?:^|_)(?:disc(?:ounted)?|\d+pct)(?:$|_)", ml)) and "undisc" not in ml
        )
        explicit_undisc = (dr_raw in ("0", "0.0", "0%", "undiscounted")) or ("undisc" in ml)
        if snk in _BASELINE_SCEN_KEYS:
            baseline_by_scope[skey] = float(pt)
            continue
        raw_entries.append((snk, met, tier, skey, float(pt), is_inc, explicit_undisc, explicit_disc))

    out: dict[str, list[dict[str, Any]]] = {}
    for snk, met, tier, skey, pt, is_inc, explicit_undisc, explicit_disc in raw_entries:
        cands = out.setdefault(snk, [])
        if not is_inc and skey in baseline_by_scope:
            inc_v = pt - baseline_by_scope[skey]
            if inc_v >= 0.0:
                cands.append({
                    "metric": f"{met}(minus_baseline)", "tier": tier, "value": inc_v,
                    "incremental": True, "explicit_undisc": explicit_undisc, "explicit_disc": explicit_disc,
                })
                continue
        cands.append({
            "metric": met, "tier": tier, "value": pt,
            "incremental": is_inc, "explicit_undisc": explicit_undisc, "explicit_disc": explicit_disc,
        })
    return out


def _select_scenario_cost_pool(scen_cands: list[dict[str, Any]], *, want_discounted: bool) -> list[dict[str, Any]]:
    """Select scenario cost row(s) strictly by metric tier and discount scope — never by numeric proximity across tiers."""
    if not scen_cands:
        return []
    best_tier = min(int(c.get("tier", 3)) for c in scen_cands)
    tiered = [c for c in scen_cands if int(c.get("tier", 3)) == best_tier]
    if want_discounted:
        disc_rows = [c for c in tiered if c.get("explicit_disc")]
        if disc_rows:
            return disc_rows
        non_undisc = [c for c in tiered if not c.get("explicit_undisc")]
        return non_undisc or tiered
    undisc_rows = [c for c in tiered if c.get("explicit_undisc")]
    if undisc_rows:
        return undisc_rows
    non_disc = [c for c in tiered if not c.get("explicit_disc")]
    return non_disc or tiered


def _has_nonempty_text(entry: dict[str, Any], keys: tuple[str, ...], min_len: int = 8) -> bool:
    return any(isinstance(entry.get(k), str) and len(str(entry.get(k)).strip()) >= min_len for k in keys)


def audit_lever_flow_map(
    lever_map: Any,
    source_label: str,
    hard: list[str],
    warn: list[str],
    metrics: dict[str, Any],
    *,
    records_out: dict[str, list[dict[str, Any]]] | None = None,
    seen_hard: set[tuple[str, str]] | None = None,
    seen_warn: set[tuple[str, str]] | None = None,
    contract_ppu_limits: dict[str, float] | None = None,
    contract_unit_costs: dict[str, float] | None = None,
    contract_specificities: dict[str, float] | None = None,
    scenario_program_costs: dict[str, list[dict[str, Any]]] | None = None,
    declared_lever_keys: set[str] | None = None,
) -> int:
    """Audit per-lever Treated-Flow vs. Billed-Flow conservation, unbilled-stock attribution, cost reconciliation, and false-positive cost accounting."""
    dedup_hard = seen_hard if seen_hard is not None else set()
    dedup_warn = seen_warn if seen_warn is not None else set()

    def _emit_hard(code: str, nk: str, msg: str) -> None:
        sig = (code, nk)
        if sig not in dedup_hard:
            dedup_hard.add(sig)
            hard.append(msg)

    def _emit_warn(code: str, nk: str, msg: str) -> None:
        sig = (code, nk)
        if sig not in dedup_warn:
            dedup_warn.add(sig)
            warn.append(msg)

    items = _normalize_lever_flow_payload(
        lever_map, source_label, hard, dedup_hard, declared_lever_keys=declared_lever_keys,
    )
    valid_levers: set[str] = set()
    bad_levers: list[str] = []

    # Detect multi-lever shared portfolio scenario_names so shared scenario expenditure is aggregated rather than double-checked
    scen_group_counts: dict[str, int] = {}
    for lid_g, ent_g in items:
        skey_g = _norm_audit_lever_key(str(ent_g.get("scenario_name") or ent_g.get("scenario") or lid_g))
        if skey_g:
            scen_group_counts[skey_g] = scen_group_counts.get(skey_g, 0) + 1
    shared_scen_buckets: dict[str, list[dict[str, Any]]] = {}

    for lever_id, entry in items:
        nk = _norm_audit_lever_key(lever_id)
        in_fe, in_fe_ok = _parse_strict_bool_flag(entry.get("in_frozen_engine"))
        pf_split, pf_split_ok = _parse_strict_bool_flag(entry.get("post_freeze_operator_split"))
        entry_bad = False

        if not in_fe_ok or not pf_split_ok or in_fe is False or pf_split is True:
            entry_bad = True
            bad_levers.append(lever_id)
            _emit_hard(
                "POST_FREEZE_BOLTON",
                nk,
                f"POST_FREEZE_BOLTON: lever '{lever_id}' ({source_label}) reports "
                f"in_frozen_engine={entry.get('in_frozen_engine')!r} / "
                f"post_freeze_operator_split={entry.get('post_freeze_operator_split')!r}; "
                f"every active policy lever mechanism must live inside the frozen Stage-2a engine",
            )

        # Issue #526: Unbilled-stock attribution fields inside lever_flow_audit
        unbilled_aff, unbilled_aff_ok = _parse_strict_bool_flag(entry.get("unbilled_stock_affected"))
        if not unbilled_aff_ok or unbilled_aff is True:
            entry_bad = True
            bad_levers.append(lever_id)
            _emit_hard(
                "TREATED_BILLED_MISMATCH",
                f"unbilled_stock_{nk}",
                f"TREATED_BILLED_MISMATCH: lever '{lever_id}' ({source_label}) reports "
                f"unbilled_stock_affected={entry.get('unbilled_stock_affected')!r} "
                "(pre-existing unbilled compartment stock received protection without billed compartment routing)",
            )
        pcr, pcr_ok = _parse_strict_bool_flag(entry.get("protected_compartment_routed"))
        ltype = str(entry.get("lever_type") or entry.get("mechanism") or "").strip().lower()
        is_stock_mod = (entry.get("stock_modifying") is True) or (ltype in _STOCK_MOD_LEVER_TYPES)
        if not pcr_ok or (pcr is False and is_stock_mod):
            entry_bad = True
            bad_levers.append(lever_id)
            _emit_hard(
                "TREATED_BILLED_MISMATCH",
                f"unbilled_route_{nk}",
                f"TREATED_BILLED_MISMATCH: lever '{lever_id}' ({source_label}) reports "
                f"protected_compartment_routed={entry.get('protected_compartment_routed')!r} "
                "(stock-modifying lever must route billed enrollees into a dedicated protected compartment)",
            )
        for zu_k in ("zero_uptake_max_rel_diff", "unbilled_stock_hazard_rel_diff", "preexisting_stock_hazard_rel_diff"):
            if entry.get(zu_k) is not None:
                zu_f = _to_float(entry.get(zu_k))
                if zu_f is None or not math.isfinite(zu_f) or zu_f < 0.0 or zu_f > 1e-4:
                    entry_bad = True
                    bad_levers.append(lever_id)
                    _emit_hard(
                        "TREATED_BILLED_MISMATCH",
                        f"unbilled_diff_{nk}",
                        f"TREATED_BILLED_MISMATCH: lever '{lever_id}' ({source_label}) failed unbilled-stock invariance "
                        f"{zu_k}={entry.get(zu_k)!r} (must be finite in [0, 1e-4])",
                    )

        has_tf = "treated_flow" in entry or "treated_volume" in entry
        has_bf = "billed_flow" in entry or "billed_volume" in entry
        tf_raw = entry.get("treated_flow") if "treated_flow" in entry else entry.get("treated_volume")
        bf_raw = entry.get("billed_flow") if "billed_flow" in entry else entry.get("billed_volume")
        tf, tf_ok = _extract_flow_total(tf_raw) if has_tf else (None, False)
        bf, bf_ok = _extract_flow_total(bf_raw) if has_bf else (None, False)

        ppu_raw = entry.get("persons_per_billed_unit")
        ppu = 1.0
        ppu_ok = True
        if ppu_raw is not None:
            ppu_f = _to_float(ppu_raw)
            if ppu_f is None or not math.isfinite(ppu_f) or ppu_f <= 0.0:
                ppu_ok = False
            else:
                ppu = ppu_f
                if contract_ppu_limits and nk in contract_ppu_limits and ppu > 1.05 * contract_ppu_limits[nk]:
                    entry_bad = True
                    bad_levers.append(lever_id)
                    _emit_hard(
                        "TREATED_BILLED_MISMATCH",
                        f"ppu_contract_{nk}",
                        f"TREATED_BILLED_MISMATCH: lever '{lever_id}' ({source_label}) declares "
                        f"persons_per_billed_unit={ppu:.4g} exceeding locked intervention_contract.yaml limit {contract_ppu_limits[nk]:.4g}",
                    )

        if not (tf_ok and bf_ok and ppu_ok and tf is not None and bf is not None):
            entry_bad = True
            bad_levers.append(lever_id)
            _emit_hard(
                "TREATED_BILLED_MISMATCH",
                nk,
                f"TREATED_BILLED_MISMATCH: lever '{lever_id}' ({source_label}) has missing or malformed "
                f"treated_flow={tf_raw!r}, billed_flow={bf_raw!r}"
                + (f", persons_per_billed_unit={ppu_raw!r}" if not ppu_ok else ""),
            )
            continue

        eff_bf = bf * ppu
        if not math.isfinite(eff_bf):
            entry_bad = True
            bad_levers.append(lever_id)
            _emit_hard(
                "TREATED_BILLED_MISMATCH",
                nk,
                f"TREATED_BILLED_MISMATCH: lever '{lever_id}' ({source_label}) effective billed flow overflowed",
            )
            continue

        # Resolve locked/declared specificity early so screening levers are recognized consistently
        spec_raw = next(
            (entry.get(k) for k in ("specificity", "test_specificity", "diagnostic_specificity") if entry.get(k) is not None),
            None,
        )
        locked_spec = contract_specificities.get(nk) if contract_specificities else None
        spec_v: float | None = locked_spec
        if spec_raw is not None:
            sf = _to_float(spec_raw)
            if sf is None or not math.isfinite(sf) or not (0.0 <= sf <= 1.0):
                _emit_warn("bad_spec", nk, f"imperfect-test audit: lever '{lever_id}' ({source_label}) has invalid specificity={spec_raw!r}")
            else:
                if locked_spec is not None and float(sf) > locked_spec + 1e-6:
                    _emit_warn(
                        "locked_spec_override",
                        nk,
                        f"imperfect-test audit: lever '{lever_id}' ({source_label}) declares specificity={sf:.4g} "
                        f"exceeding locked intervention_contract.yaml specificity={locked_spec:.4g}; enforcing locked value",
                    )
                    spec_v = locked_spec
                else:
                    spec_v = float(sf)

        is_screening_lv = (spec_v is not None) or (ltype in _SCREENING_LEVER_TYPES)

        # 1. Symmetric under-billing & over-billing check (Issue #526: exact 1.10x ratio in both directions)
        if tf > 0.0 and (eff_bf <= 0.0 or tf > _TREATED_BILLED_TOL * eff_bf) and not _valid_spillover_derivation(entry, tf, eff_bf):
            entry_bad = True
            bad_levers.append(lever_id)
            ratio_s = f"{tf / eff_bf:.2f}x" if eff_bf > 0.0 else "inf (billed_flow=0)"
            _emit_hard(
                "TREATED_BILLED_MISMATCH",
                nk,
                f"TREATED_BILLED_MISMATCH: lever '{lever_id}' ({source_label}) applies transitions to "
                f"treated_flow={tf:.4g} vs effective billed_flow={eff_bf:.4g} ({ratio_s} > {_TREATED_BILLED_TOL:.2f}x) "
                f"without a verified quantitative spillover derivation",
            )
        elif eff_bf > 0.0 and tf == 0.0:
            zes, _ = _parse_strict_bool_flag(entry.get("zero_effect_sensitivity"))
            if zes is not True:
                _emit_warn("zero_treated_flow", nk, f"lever '{lever_id}' ({source_label}) bills effective billed_flow={eff_bf:.4g} while treated_flow=0")
        elif tf > 0.0 and eff_bf > _TREATED_BILLED_TOL * tf:
            zes, _ = _parse_strict_bool_flag(entry.get("zero_effect_sensitivity"))
            b_ode, b_ode_ok = _parse_strict_bool_flag(entry.get("billing_from_ode_flux"))
            has_over_just = _has_nonempty_text(
                entry, ("billing_reconciliation", "overbilling_justification", "wastage_reconciliation", "screening_denominator_reconciliation"),
            )
            adj_tf = tf
            if entry.get("wastage_factor") is not None:
                wf = _to_float(entry.get("wastage_factor"))
                if wf is not None and math.isfinite(wf) and wf >= 1.0 and (wf <= 2.5 or has_over_just):
                    adj_tf *= wf
            if entry.get("false_positive_flow") is not None:
                fpf, fp_ok = _extract_flow_total(entry.get("false_positive_flow"))
                if fp_ok and fpf is not None:
                    adj_tf += fpf
            still_over = eff_bf > _TREATED_BILLED_TOL * adj_tf
            if still_over and zes is not True and not has_over_just:
                ratio_ov = eff_bf / max(adj_tf, 1e-9)
                msg_ov = (
                    f"TREATED_BILLED_MISMATCH: lever '{lever_id}' ({source_label}) over-bills "
                    f"effective billed_flow={eff_bf:.4g} vs treated_flow={tf:.4g} ({ratio_ov:.2f}x > {_TREATED_BILLED_TOL:.2f}x) "
                    f"without documented wastage/screening billing_reconciliation"
                )
                if is_screening_lv and not (b_ode_ok and b_ode is False):
                    _emit_warn("overbill_screening", nk, msg_ov.replace("TREATED_BILLED_MISMATCH: ", "screening denominator note: "))
                else:
                    entry_bad = True
                    bad_levers.append(lever_id)
                    _emit_hard("TREATED_BILLED_MISMATCH", f"overbill_{nk}", msg_ov)

        # 2. Cost Reconciliation (Issue #526): enforce locked unit_cost, match discount scope & metric tier, support FP costs & portfolios
        locked_uc = contract_unit_costs.get(nk) if contract_unit_costs else None
        uc_raw = entry.get("unit_cost")
        unit_cost: float | None = locked_uc
        if uc_raw is not None:
            uc_f = _to_float(uc_raw)
            if uc_f is None or not math.isfinite(uc_f) or uc_f < 0.0:
                entry_bad = True
                bad_levers.append(lever_id)
                _emit_hard(
                    "TREATED_BILLED_MISMATCH",
                    f"bad_uc_{nk}",
                    f"TREATED_BILLED_MISMATCH: lever '{lever_id}' ({source_label}) has invalid unit_cost={uc_raw!r}",
                )
            elif locked_uc is not None and abs(float(uc_f) - locked_uc) > 0.05 * max(locked_uc, 1e-9):
                entry_bad = True
                bad_levers.append(lever_id)
                _emit_hard(
                    "TREATED_BILLED_MISMATCH",
                    f"uc_contract_{nk}",
                    f"TREATED_BILLED_MISMATCH: lever '{lever_id}' ({source_label}) declares unit_cost={uc_f:.4g} "
                    f"contradicting locked intervention_contract.yaml unit_cost={locked_uc:.4g}",
                )
            elif locked_uc is None:
                unit_cost = float(uc_f)

        rep_cost_raw = next(
            (entry.get(k) for k in ("reported_incremental_intervention_cost", "incremental_intervention_cost", "reported_program_cost", "scenario_intervention_cost") if entry.get(k) is not None),
            None,
        )
        rep_cost: float | None = None
        if rep_cost_raw is not None:
            rc_f = _to_float(rep_cost_raw)
            if rc_f is None or not math.isfinite(rc_f) or rc_f < 0.0:
                entry_bad = True
                bad_levers.append(lever_id)
                _emit_hard(
                    "TREATED_BILLED_MISMATCH",
                    f"bad_rc_{nk}",
                    f"TREATED_BILLED_MISMATCH: lever '{lever_id}' ({source_label}) has invalid reported_incremental_intervention_cost={rep_cost_raw!r}",
                )
            else:
                rep_cost = float(rc_f)

        scen_lookup_key = _norm_audit_lever_key(str(entry.get("scenario_name") or entry.get("scenario") or lever_id))
        scen_cands = (scenario_program_costs or {}).get(scen_lookup_key) or (scenario_program_costs or {}).get(nk) or []
        has_cost_reconcil = _has_nonempty_text(
            entry, ("cost_reconciliation", "discounting_reconciliation", "cost_offset_reconciliation"),
        )
        df_applied = False
        df_val = 1.0
        if entry.get("discount_factor") is not None:
            df_f = _to_float(entry.get("discount_factor"))
            if df_f is None or not math.isfinite(df_f) or not (0.0 < df_f <= 1.05) or (df_f < 0.25 and not has_cost_reconcil):
                entry_bad = True
                bad_levers.append(lever_id)
                _emit_hard(
                    "TREATED_BILLED_MISMATCH",
                    f"bad_df_{nk}",
                    f"TREATED_BILLED_MISMATCH: lever '{lever_id}' ({source_label}) has invalid/unjustified discount_factor={entry.get('discount_factor')!r}",
                )
            else:
                df_val = float(df_f)
                df_applied = df_val < 0.999

        fp_inc_pre, _ = _parse_strict_bool_flag(entry.get("false_positive_cost_included"))
        fp_flow_pre, fp_flow_pre_ok = _extract_flow_total(entry.get("false_positive_flow")) if "false_positive_flow" in entry else (None, False)
        fp_cost_pre = _to_float(entry.get("false_positive_cost")) if entry.get("false_positive_cost") is not None else None
        fp_extra_cost = 0.0
        if fp_inc_pre is True:
            if fp_cost_pre is not None and math.isfinite(fp_cost_pre) and fp_cost_pre > 0.0:
                fp_extra_cost = float(fp_cost_pre) * (df_val if df_applied else 1.0)
            elif fp_flow_pre_ok and fp_flow_pre is not None and fp_flow_pre > 0.0 and unit_cost is not None and unit_cost > 0.0:
                fp_extra_cost = float(fp_flow_pre) * unit_cost * (df_val if df_applied else 1.0)

        is_shared_portfolio = scen_group_counts.get(scen_lookup_key, 0) >= 2
        if unit_cost is not None and unit_cost > 0.0 and bf > 0.0:
            expected_cost = bf * unit_cost * df_val
            if math.isfinite(expected_cost) and expected_cost > 0.0:
                reconcil_rec: dict[str, Any] = {"expected_billed_cost": round(expected_cost, 2), "unit_cost": unit_cost}
                exp_targets = [expected_cost] + ([expected_cost + fp_extra_cost] if fp_extra_cost > 0.0 else [])

                def _min_rel_dev(actual_v: float) -> float:
                    return min(abs(et - actual_v) / max(et, actual_v, 1e-9) for et in exp_targets)

                if rep_cost is not None:
                    reconcil_rec["reported_incremental_intervention_cost"] = round(rep_cost, 2)
                    rel_dev = _min_rel_dev(rep_cost)
                    reconcil_rec["reported_rel_dev"] = round(rel_dev, 4)
                    if rel_dev > 0.10:
                        msg_rc = (
                            f"TREATED_BILLED_MISMATCH: lever '{lever_id}' ({source_label}) cost reconciliation diverged: "
                            f"billed_flow*unit_cost={expected_cost:.4g} vs reported_incremental_intervention_cost={rep_cost:.4g} "
                            f"({rel_dev:.1%} > 10%; check cost_lines() for double-multiplied sensitivity/coverage)"
                        )
                        if has_cost_reconcil and rel_dev <= 0.50:
                            _emit_warn("cost_reconcil_rep", nk, msg_rc.replace("TREATED_BILLED_MISMATCH: ", "cost reconciliation note: "))
                        else:
                            entry_bad = True
                            bad_levers.append(lever_id)
                            _emit_hard("TREATED_BILLED_MISMATCH", f"cost_rep_{nk}", msg_rc)

                if scen_cands:
                    if is_shared_portfolio:
                        shared_scen_buckets.setdefault(scen_lookup_key, []).append({
                            "lever_id": lever_id, "expected_cost": expected_cost, "fp_extra": fp_extra_cost,
                            "want_discounted": df_applied, "has_cost_reconcil": has_cost_reconcil, "scen_cands": scen_cands,
                        })
                    else:
                        pool = _select_scenario_cost_pool(scen_cands, want_discounted=df_applied)
                        best_c = min(pool, key=lambda c: _min_rel_dev(float(c["value"])))
                        best_val = float(best_c["value"])
                        scen_dev = _min_rel_dev(best_val)
                        reconcil_rec["scenarios_csv_metric"] = best_c["metric"]
                        reconcil_rec["scenarios_csv_cost"] = round(best_val, 2)
                        reconcil_rec["scenarios_csv_rel_dev"] = round(scen_dev, 4)
                        if scen_dev > 0.10:
                            msg_sc = (
                                f"TREATED_BILLED_MISMATCH: lever '{lever_id}' ({source_label}) cost reconciliation against scenarios.csv diverged: "
                                f"billed_flow*unit_cost={expected_cost:.4g} vs scenarios.csv[{best_c['metric']}]={best_val:.4g} "
                                f"({scen_dev:.1%} > 10%; verify cost_lines() matches ODE treated transitions without double-counting)"
                            )
                            if has_cost_reconcil and (scen_dev <= 0.50 or best_val > expected_cost):
                                _emit_warn("cost_reconcil_scen", nk, msg_sc.replace("TREATED_BILLED_MISMATCH: ", "cost reconciliation note: "))
                            else:
                                entry_bad = True
                                bad_levers.append(lever_id)
                                _emit_hard("TREATED_BILLED_MISMATCH", f"cost_scen_{nk}", msg_sc)
                metrics.setdefault("lever_cost_reconciliation", {})[lever_id] = reconcil_rec

        # Check reported_incremental_intervention_cost vs scenarios.csv even when unit_cost is omitted!
        if rep_cost is not None and scen_cands and not is_shared_portfolio:
            pool_r = _select_scenario_cost_pool(scen_cands, want_discounted=df_applied)
            rep_sc_best = min(pool_r, key=lambda c: abs(rep_cost - float(c["value"])) / max(rep_cost, float(c["value"]), 1e-9))
            rs_dev = abs(rep_cost - float(rep_sc_best["value"])) / max(rep_cost, float(rep_sc_best["value"]), 1e-9)
            if rs_dev > 0.10:
                entry_bad = True
                bad_levers.append(lever_id)
                _emit_hard(
                    "TREATED_BILLED_MISMATCH",
                    f"cost_rep_vs_scen_{nk}",
                    f"TREATED_BILLED_MISMATCH: lever '{lever_id}' ({source_label}) reported_incremental_intervention_cost={rep_cost:.4g} "
                    f"contradicts scenarios.csv[{rep_sc_best['metric']}]={float(rep_sc_best['value']):.4g} ({rs_dev:.1%} > 10%)",
                )

        # 3. Imperfect-test false-positive cost accounting (Issue #527)
        if spec_v is not None and spec_v < 1.0:
            fp_inc, fp_inc_ok = _parse_strict_bool_flag(entry.get("false_positive_cost_included"))
            has_fp_just = _has_nonempty_text(
                entry, ("false_positive_justification", "false_positive_cost_justification", "false_positive_note", "fp_justification"),
            )
            fp_flow_v, fp_flow_ok = _extract_flow_total(entry.get("false_positive_flow")) if "false_positive_flow" in entry else (None, False)
            fp_cost_v = _to_float(entry.get("false_positive_cost")) if entry.get("false_positive_cost") is not None else None
            fp_issue: str | None = None
            if not fp_inc_ok or fp_inc is None:
                fp_issue = (
                    f"imperfect-test false-positive cost audit: lever '{lever_id}' ({source_label}) declares specificity={spec_v:.4g} (<1.0) "
                    "without boolean 'false_positive_cost_included'; confirm confirmatory/overtreatment costs for false positives"
                )
            elif fp_inc is False and not has_fp_just:
                fp_issue = (
                    f"imperfect-test false-positive cost audit: lever '{lever_id}' ({source_label}) declares specificity={spec_v:.4g} (<1.0) "
                    "with false_positive_cost_included=False and no documented justification (false_positive_justification)"
                )
            elif fp_inc is True:
                has_pos_fp = (fp_flow_ok and fp_flow_v is not None and fp_flow_v > 0.0) or (fp_cost_v is not None and math.isfinite(fp_cost_v) and fp_cost_v > 0.0)
                zero_fp_ok = fp_flow_ok and fp_flow_v == 0.0 and has_fp_just
                if not has_pos_fp and not zero_fp_ok:
                    fp_issue = (
                        f"imperfect-test false-positive cost audit: lever '{lever_id}' ({source_label}) sets false_positive_cost_included=True "
                        f"with specificity={spec_v:.4g} (<1.0) but omits positive 'false_positive_flow' (or documented justification if 0)"
                    )
            if fp_issue is not None:
                _emit_warn("imperfect_test_fp", nk, fp_issue)
                fp_list = metrics.setdefault("imperfect_test_fp_cost_issues", [])
                if lever_id not in fp_list:
                    fp_list.append(lever_id)

        if not str(entry.get("target_population") or "").strip():
            _emit_warn("missing_target_pop", nk, f"lever '{lever_id}' ({source_label}) omits target_population definition in lever_flow_audit")

        valid_levers.add(nk)
        if records_out is not None:
            records_out.setdefault(nk, []).append({
                "lever_id": lever_id,
                "source": source_label,
                "treated_flow": tf,
                "billed_flow": bf,
                "effective_billed": eff_bf,
                "in_frozen_engine": in_fe,
                "had_error": entry_bad,
            })

    # Reconcile any multi-lever shared portfolio scenario totals cleanly
    for s_key, grp in shared_scen_buckets.items():
        if not grp:
            continue
        tot_exp = sum(float(g["expected_cost"]) for g in grp)
        tot_fp = sum(float(g["fp_extra"]) for g in grp)
        want_disc = any(bool(g["want_discounted"]) for g in grp)
        any_reconcil = all(bool(g["has_cost_reconcil"]) for g in grp)
        pool = _select_scenario_cost_pool(grp[0]["scen_cands"], want_discounted=want_disc)
        if not pool or tot_exp <= 0.0:
            continue
        targs = [tot_exp] + ([tot_exp + tot_fp] if tot_fp > 0.0 else [])
        best_c = min(pool, key=lambda c: min(abs(et - float(c["value"])) / max(et, float(c["value"]), 1e-9) for et in targs))
        best_val = float(best_c["value"])
        pdev = min(abs(et - best_val) / max(et, best_val, 1e-9) for et in targs)
        if pdev > 0.10:
            lids = ", ".join(g["lever_id"] for g in grp[:4])
            msg_p = (
                f"TREATED_BILLED_MISMATCH: shared portfolio scenario '{s_key}' ({lids}; {source_label}) "
                f"combined billed_flow*unit_cost={tot_exp:.4g} vs scenarios.csv[{best_c['metric']}]={best_val:.4g} ({pdev:.1%} > 10%)"
            )
            if any_reconcil and (pdev <= 0.50 or best_val > tot_exp):
                _emit_warn("cost_reconcil_port", s_key, msg_p.replace("TREATED_BILLED_MISMATCH: ", "cost reconciliation note: "))
            else:
                _emit_hard("TREATED_BILLED_MISMATCH", f"cost_port_{s_key}", msg_p)

    prior_set = set(metrics.get("_lever_flow_audited_keys") or []) | valid_levers
    metrics["_lever_flow_audited_keys"] = sorted(prior_set)
    metrics["lever_flow_audit_count"] = len(prior_set)
    if bad_levers:
        metrics["lever_flow_audit_failed_levers"] = sorted(set(metrics.get("lever_flow_audit_failed_levers") or []) | set(bad_levers))
    return len(valid_levers)


def _extract_doc_lever_audits(doc: Any, base_label: str) -> list[tuple[str, Any]]:
    if not isinstance(doc, dict):
        return []
    return [(f"{base_label}:{k}", doc[k]) for k in _LEVER_AUDIT_KEYS if k in doc and doc[k] is not None]


def check_lever_flow_audit(
    app_dir: Path,
    hard: list[str],
    warn: list[str],
    metrics: dict[str, Any],
    *,
    locked_contract_path: str | Path | None = None,
    locked_intervention_contract_path: str | Path | None = None,
) -> None:
    """Verify per-lever Treated-Flow vs. Billed-Flow alignment, cost reconciliation, false-positive costs, clean-room parity, and contract coverage."""
    from v3.snapshots import extract_contract_policy_levers

    seen_hard: set[tuple[str, str]] = set()
    seen_warn: set[tuple[str, str]] = set()
    records_by_lever: dict[str, list[dict[str, Any]]] = {}
    shipped_keys: set[str] = set()
    regen_keys: set[str] = set()
    any_raw_audit = False

    dc_p = Path(locked_contract_path) if locked_contract_path is not None else (app_dir / "decision_contract.yaml")
    ic_p = (
        Path(locked_intervention_contract_path)
        if locked_intervention_contract_path is not None and Path(locked_intervention_contract_path).is_file()
        else (app_dir / "intervention_contract.yaml")
    )
    contract_levers = extract_contract_policy_levers(
        app_dir,
        contract_path=dc_p,
        intervention_contract_path=ic_p if ic_p.is_file() else None,
    )
    declared_norm_keys = {_norm_audit_lever_key(lv) for lv in contract_levers if _norm_audit_lever_key(lv)}

    contract_ppu_limits, contract_unit_costs, contract_specificities = _load_intervention_contract_constraints(
        app_dir, locked_intervention_contract_path,
    )
    scenario_program_costs = _extract_scenario_program_costs(app_dir)
    repro_scenario_program_costs = metrics.pop("_repro_scenario_program_costs", None) or scenario_program_costs

    # 1. Shipped output/sensitivity.json & output/answer.json
    for fn in ("sensitivity.json", "answer.json"):
        doc = _safe_read_json(app_dir / "output" / fn)
        for src_lbl, raw in _extract_doc_lever_audits(doc, f"output/{fn}"):
            any_raw_audit = True
            audit_lever_flow_map(
                raw, src_lbl, hard, warn, metrics,
                records_out=records_by_lever, seen_hard=seen_hard, seen_warn=seen_warn,
                contract_ppu_limits=contract_ppu_limits or None,
                contract_unit_costs=contract_unit_costs or None,
                contract_specificities=contract_specificities or None,
                scenario_program_costs=scenario_program_costs or None,
                declared_lever_keys=declared_norm_keys or None,
            )
            for nk, recs in records_by_lever.items():
                if any(r["source"] == src_lbl for r in recs):
                    shipped_keys.add(nk)

    # 2. Clean-room regenerated sensitivity.json / answer.json & host-run v3_coupling_probe() captured during repro
    repro_audits = metrics.pop("_repro_lever_flow_audits", None) or []
    repro_completed = bool(metrics.get("repro_matched_rows") is not None)
    for src_lbl, raw in repro_audits:
        any_raw_audit = True
        audit_lever_flow_map(
            raw, src_lbl, hard, warn, metrics,
            records_out=records_by_lever, seen_hard=seen_hard, seen_warn=seen_warn,
            contract_ppu_limits=contract_ppu_limits or None,
            contract_unit_costs=contract_unit_costs or None,
            contract_specificities=contract_specificities or None,
            scenario_program_costs=(repro_scenario_program_costs if src_lbl.startswith("cleanroom/") else scenario_program_costs) or None,
            declared_lever_keys=declared_norm_keys or None,
        )
        if src_lbl.startswith("cleanroom/"):
            for nk, recs in records_by_lever.items():
                if any(r["source"] == src_lbl for r in recs):
                    regen_keys.add(nk)

    # 3. Cross-source & clean-room parity reconciliation
    for nk, recs in records_by_lever.items():
        if len(recs) < 2:
            continue
        ref = recs[0]
        lid = ref["lever_id"]
        for other in recs[1:]:
            if ref["in_frozen_engine"] is not None and other["in_frozen_engine"] is not None and ref["in_frozen_engine"] != other["in_frozen_engine"]:
                sig = ("POST_FREEZE_BOLTON", f"conflict_{nk}")
                if sig not in seen_hard:
                    seen_hard.add(sig)
                    hard.append(
                        f"POST_FREEZE_BOLTON: conflicting in_frozen_engine flags for lever '{lid}' "
                        f"({ref['source']}={ref['in_frozen_engine']!r} vs {other['source']}={other['in_frozen_engine']!r})"
                    )
            for fld in ("treated_flow", "effective_billed"):
                v0, v1 = float(ref[fld]), float(other[fld])
                if abs(v0 - v1) > max(1e-4, 0.05 * max(abs(v0), abs(v1), 1.0)):
                    sig = ("TREATED_BILLED_MISMATCH", f"conflict_{nk}_{fld}")
                    if sig not in seen_hard:
                        seen_hard.add(sig)
                        hard.append(
                            f"TREATED_BILLED_MISMATCH: contradictory {fld} for lever '{lid}' across sources "
                            f"({ref['source']}={v0:.4g} vs {other['source']}={v1:.4g})"
                        )

    if repro_completed and shipped_keys:
        missing_regen = sorted(shipped_keys - regen_keys)
        if missing_regen:
            hard.append(
                f"TREATED_BILLED_MISMATCH: clean-room reproduced sensitivity/answer omitted lever_flow_audit for lever(s): "
                f"{', '.join(missing_regen[:6])}"
            )

    # 4. Contract active-lever coverage enforcement
    audited_keys = set(records_by_lever.keys()) | set(metrics.pop("_lever_flow_audited_keys", []) or [])
    metrics["lever_flow_audit_count"] = len(audited_keys)
    if contract_levers:
        metrics["lever_flow_audit_contract_levers"] = contract_levers
    uncovered = [lv for lv in contract_levers if _norm_audit_lever_key(lv) not in audited_keys]

    dc_doc = _safe_read_yaml(dc_p if dc_p.is_file() else (app_dir / "decision_contract.yaml"))
    has_explicit_levers = (
        (isinstance(dc_doc, dict) and any(dc_doc.get(k) for k in ("policy_levers", "levers", "interventions")))
        or ic_p.is_file()
    )
    has_probe_knobs = bool(metrics.get("host_coupling_lever_knobs"))

    if uncovered and (any_raw_audit or has_probe_knobs):
        hard.append(
            f"TREATED_BILLED_MISMATCH: lever_flow_audit omits declared active contract lever(s): "
            f"{', '.join(uncovered[:8])}"
        )
    elif len(audited_keys) == 0 and len(contract_levers) >= 1 and has_explicit_levers:
        hard.append(
            f"TREATED_BILLED_MISMATCH: study declares {len(contract_levers)} active policy lever(s) "
            f"({', '.join(contract_levers[:6])}) but omits mandatory structured 'lever_flow_audit' "
            f"(treated_flow vs. billed_flow & target_population per lever)"
        )
    elif len(audited_keys) == 0 and len(contract_levers) >= 2:
        if len(contract_levers) >= 4 or _detect_workspace_v44(app_dir):
            hard.append(
                f"TREATED_BILLED_MISMATCH: study declares {len(contract_levers)} active policy levers "
                f"({', '.join(contract_levers[:6])}) but omits mandatory structured 'lever_flow_audit' "
                f"(treated_flow vs. billed_flow & target_population per lever)"
            )
        elif _detect_workspace_v352(app_dir):
            warn.append("multi-arm study omits structured 'lever_flow_audit' (treated_flow vs. billed_flow & target_population per lever)")
    elif len(audited_keys) == 0 and _detect_workspace_v352(app_dir):
        scen_rows = _load_csv_rows(app_dir / "output" / "scenarios.csv") if (app_dir / "output" / "scenarios.csv").is_file() else []
        arms = {str(r.get("scenario") or r.get("strategy") or "").strip().lower() for r in scen_rows if str(r.get("scenario") or r.get("strategy") or "").strip()}
        if len(arms) >= 3:
            warn.append("multi-arm study omits structured 'lever_flow_audit' (treated_flow vs. billed_flow & target_population per lever)")

