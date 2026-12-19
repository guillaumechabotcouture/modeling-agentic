"""Typed canonical output writers for Stage-2a calibration, Stage-2b holdout, policy bundles, and coupling probes.

Replacing hand-rolled JSON/CSV/YAML assembly in prompts with these helpers prevents schema/key-name
drift (`targets` vs `pivotal_targets`, recursive ESS/R-hat mis-scans, `holdout_fit.csv` split leakage,
stale `posterior_draws_sha256`, and `scenarios.csv` NaN/CI inversions) at write time.
"""
from __future__ import annotations

import csv
import io
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import yaml

from v3._contract_utils import (
    atomic_write_text,
    is_holdout_fit_split,
)

SCHEMA_WRITER_TAG = "v3.lib.artifacts.v1"

_FIT_CSV_BASE_COLS = (
    "split",
    "metric",
    "stratum",
    "period",
    "observed",
    "modeled",
    "ci_low",
    "ci_high",
)


def _check_finite_float(val: Any, label: str) -> float:
    if isinstance(val, bool) or val is None:
        raise ValueError(f"{label} must be a finite number, got {val!r}")
    try:
        fv = float(val)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must be a finite number, got {val!r}") from exc
    if not math.isfinite(fv):
        raise ValueError(f"{label} must be finite, got {val!r}")
    return fv


def _opt_finite_float(val: Any, label: str) -> float | None:
    if val is None or (isinstance(val, str) and not val.strip()):
        return None
    return _check_finite_float(val, label)


def _sanitize_json_strict(obj: Any, path: str = "$") -> Any:
    """Validate that a JSON payload contains zero NaN/Inf floats and return a plain JSON-serializable copy."""
    if obj is None or isinstance(obj, (bool, int, str)):
        return obj
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"Non-finite float {obj!r} at {path}")
        return obj
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, Mapping):
        return {str(k): _sanitize_json_strict(v, f"{path}.{k}") for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json_strict(v, f"{path}[{i}]") for i, v in enumerate(obj)]
    # Handle numpy scalar / array cleanly without importing numpy unconditionally
    if hasattr(obj, "item") and callable(obj.item):
        return _sanitize_json_strict(obj.item(), path)
    if hasattr(obj, "tolist") and callable(obj.tolist):
        return _sanitize_json_strict(obj.tolist(), path)
    raise TypeError(f"Unsupported value type {type(obj).__name__} at {path}")


def _write_json_atomic(path: Path, payload: Any) -> Path:
    clean = _sanitize_json_strict(payload)
    atomic_write_text(path, json.dumps(clean, indent=2, allow_nan=False) + "\n")
    return path


def _write_csv_atomic(path: Path, fieldnames: Sequence[str], rows: Sequence[Mapping[str, Any]]) -> Path:
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(fieldnames), extrasaction="ignore")
    writer.writeheader()
    for r in rows:
        writer.writerow({k: ("" if r.get(k) is None else r.get(k)) for k in fieldnames})
    atomic_write_text(path, buf.getvalue())
    return path


@dataclass
class CouplingProbeResult:
    """Canonical typed return value for `v3_coupling_probe(data_dir)`."""

    status_quo_train_modeled: dict[str, float]
    status_quo_outcomes: dict[str, float]
    perturbed_outcomes: dict[str, float]
    perturbed_scenario_name: str
    status_quo_scenario_name: str = "status_quo"
    same_engine_verified: bool = True
    zero_ve_invariance_ok: bool | None = None
    zero_ve_max_rel_diff: float | None = None
    zero_intervention_max_rel_diff: float | None = None
    historical_intervention_present: bool | None = None
    counterfactual_direction_ok: bool | None = None
    lever_knobs: dict[str, Any] = field(default_factory=dict)
    lever_flow_audit: dict[str, Any] | None = None
    min_state: float | dict[str, float] | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        if not self.status_quo_outcomes:
            raise ValueError("CouplingProbeResult.status_quo_outcomes must be non-empty")
        if not self.perturbed_outcomes:
            raise ValueError("CouplingProbeResult.perturbed_outcomes must be non-empty")
        pert_name = str(self.perturbed_scenario_name or "").strip()
        if not pert_name:
            raise ValueError("CouplingProbeResult.perturbed_scenario_name must be non-empty")
        sq_name = str(self.status_quo_scenario_name or "status_quo").strip() or "status_quo"
        sq_train = {
            str(k): _check_finite_float(v, f"status_quo_train_modeled[{k!r}]")
            for k, v in self.status_quo_train_modeled.items()
        }
        sq_out = {
            str(k): _check_finite_float(v, f"status_quo_outcomes[{k!r}]")
            for k, v in self.status_quo_outcomes.items()
        }
        pert_out = {
            str(k): _check_finite_float(v, f"perturbed_outcomes[{k!r}]")
            for k, v in self.perturbed_outcomes.items()
        }
        sq_scen = {(k if "|" in k else f"{sq_name}|{k}"): v for k, v in sq_out.items()}
        int_scen = {(k if "|" in k else f"{pert_name}|{k}"): v for k, v in pert_out.items()}
        doc: dict[str, Any] = {
            "schema_writer": SCHEMA_WRITER_TAG,
            "status_quo_train_modeled": sq_train,
            "status_quo_scenarios": sq_scen,
            "intervention_scenarios": int_scen,
            "status_quo_outcomes": sq_out,
            "perturbed_outcomes": pert_out,
            "status_quo_scenario_name": sq_name,
            "perturbed_scenario_name": pert_name,
            "same_engine_verified": bool(self.same_engine_verified),
        }
        if self.zero_ve_invariance_ok is not None:
            doc["zero_ve_invariance_ok"] = bool(self.zero_ve_invariance_ok)
        if self.zero_ve_max_rel_diff is not None:
            doc["zero_ve_max_rel_diff"] = _check_finite_float(self.zero_ve_max_rel_diff, "zero_ve_max_rel_diff")
        if self.zero_intervention_max_rel_diff is not None:
            doc["zero_intervention_max_rel_diff"] = _check_finite_float(
                self.zero_intervention_max_rel_diff, "zero_intervention_max_rel_diff"
            )
        if self.historical_intervention_present is not None:
            doc["historical_intervention_present"] = bool(self.historical_intervention_present)
        if self.counterfactual_direction_ok is not None:
            doc["counterfactual_direction_ok"] = bool(self.counterfactual_direction_ok)
        if self.lever_knobs:
            clean_knobs = _sanitize_json_strict(self.lever_knobs, "lever_knobs")
            doc["lever_knobs"] = clean_knobs
            if isinstance(clean_knobs, dict) and all(isinstance(v, bool) for v in clean_knobs.values()):
                doc["lever_knobs_in_frozen_engine"] = dict(clean_knobs)
        if self.lever_flow_audit is not None:
            doc["lever_flow_audit"] = _sanitize_json_strict(self.lever_flow_audit, "lever_flow_audit")
        if self.min_state is not None:
            if isinstance(self.min_state, Mapping):
                doc["min_state"] = {
                    str(k): _check_finite_float(v, f"min_state[{k!r}]")
                    for k, v in self.min_state.items()
                }
            else:
                doc["min_state"] = _check_finite_float(self.min_state, "min_state")
        for ek, ev in self.extra.items():
            if ek not in doc:
                doc[str(ek)] = _sanitize_json_strict(ev, f"extra.{ek}")
        return doc

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> CouplingProbeResult:
        if not isinstance(raw, Mapping):
            raise TypeError(f"CouplingProbeResult.from_dict expects a mapping, got {type(raw).__name__}")
        known = {
            "schema_writer",
            "status_quo_train_modeled",
            "status_quo_scenarios",
            "intervention_scenarios",
            "status_quo_outcomes",
            "perturbed_outcomes",
            "status_quo_scenario_name",
            "perturbed_scenario_name",
            "same_engine_verified",
            "zero_ve_invariance_ok",
            "zero_ve_max_rel_diff",
            "zero_intervention_max_rel_diff",
            "historical_intervention_present",
            "counterfactual_direction_ok",
            "lever_knobs",
            "lever_knobs_in_frozen_engine",
            "lever_flow_audit",
            "min_state",
        }
        sq_src = raw.get("status_quo_outcomes") or raw.get("status_quo_scenarios") or {}
        pt_src = raw.get("perturbed_outcomes") or raw.get("intervention_scenarios") or {}
        knobs_src = raw.get("lever_knobs") or raw.get("lever_knobs_in_frozen_engine") or {}
        raw_ms = raw.get("min_state")
        parsed_ms: float | dict[str, float] | None = None
        if isinstance(raw_ms, Mapping):
            parsed_ms = {str(k): _check_finite_float(v, f"min_state[{k!r}]") for k, v in raw_ms.items()}
        elif raw_ms is not None:
            parsed_ms = _check_finite_float(raw_ms, "min_state")
        return cls(
            status_quo_train_modeled={
                str(k): _check_finite_float(v, f"status_quo_train_modeled[{k!r}]")
                for k, v in (raw.get("status_quo_train_modeled") or {}).items()
            },
            status_quo_outcomes={
                str(k): _check_finite_float(v, f"status_quo_outcomes[{k!r}]")
                for k, v in sq_src.items()
            },
            perturbed_outcomes={
                str(k): _check_finite_float(v, f"perturbed_outcomes[{k!r}]")
                for k, v in pt_src.items()
            },
            perturbed_scenario_name=str(raw.get("perturbed_scenario_name") or "").strip(),
            status_quo_scenario_name=str(raw.get("status_quo_scenario_name") or "status_quo").strip() or "status_quo",
            same_engine_verified=bool(raw.get("same_engine_verified", True)),
            zero_ve_invariance_ok=(
                bool(raw["zero_ve_invariance_ok"]) if raw.get("zero_ve_invariance_ok") is not None else None
            ),
            zero_ve_max_rel_diff=_opt_finite_float(raw.get("zero_ve_max_rel_diff"), "zero_ve_max_rel_diff"),
            zero_intervention_max_rel_diff=_opt_finite_float(
                raw.get("zero_intervention_max_rel_diff"), "zero_intervention_max_rel_diff"
            ),
            historical_intervention_present=(
                bool(raw["historical_intervention_present"])
                if raw.get("historical_intervention_present") is not None
                else None
            ),
            counterfactual_direction_ok=(
                bool(raw["counterfactual_direction_ok"])
                if raw.get("counterfactual_direction_ok") is not None
                else None
            ),
            lever_knobs=dict(knobs_src) if isinstance(knobs_src, Mapping) else {},
            lever_flow_audit=(dict(raw["lever_flow_audit"]) if isinstance(raw.get("lever_flow_audit"), Mapping) else None),
            min_state=parsed_ms,
            extra={str(k): v for k, v in raw.items() if str(k) not in known},
        )


def _normalize_fit_rows(
    fit_rows: Sequence[Mapping[str, Any]],
    *,
    allow_holdout: bool,
    holdout_only: bool,
) -> tuple[list[str], list[dict[str, Any]]]:
    if not fit_rows:
        raise ValueError("fit_rows must be non-empty")
    norm_rows: list[dict[str, Any]] = []
    extra_cols: list[str] = []
    extra_seen: set[str] = set()
    for idx, raw in enumerate(fit_rows):
        if not isinstance(raw, Mapping):
            raise TypeError(f"fit_rows[{idx}] must be a mapping")
        row = dict(raw)
        sp = str(row.get("split") or ("holdout" if holdout_only else "train")).strip()
        if holdout_only and not is_holdout_fit_split(sp):
            raise ValueError(f"fit_rows[{idx}] has non-holdout split={sp!r} for holdout_fit.csv")
        if (not allow_holdout) and is_holdout_fit_split(sp):
            raise ValueError(f"fit_rows[{idx}] has holdout split={sp!r} while allow_holdout=False")
        row["split"] = sp
        # Validate modeled/observed/CI numeric finiteness when populated
        if "modeled" not in row and "predicted" in row:
            row["modeled"] = row["predicted"]
        _opt_finite_float(row.get("observed"), f"fit_rows[{idx}].observed")
        _opt_finite_float(row.get("modeled"), f"fit_rows[{idx}].modeled")
        lo = _opt_finite_float(row.get("ci_low"), f"fit_rows[{idx}].ci_low")
        hi = _opt_finite_float(row.get("ci_high"), f"fit_rows[{idx}].ci_high")
        if lo is not None and hi is not None and lo > hi + 1e-9:
            raise ValueError(f"fit_rows[{idx}] has inverted CI bounds ci_low={lo} > ci_high={hi}")
        for k in row.keys():
            ks = str(k)
            if ks not in _FIT_CSV_BASE_COLS and ks not in extra_seen:
                extra_seen.add(ks)
                extra_cols.append(ks)
        norm_rows.append(row)
    return list(_FIT_CSV_BASE_COLS) + extra_cols, norm_rows


def _load_contract_pivotal_anchors(decision_contract_path: Path | None) -> dict[str, dict[str, Any]]:
    if decision_contract_path is None or not decision_contract_path.is_file() or decision_contract_path.is_symlink():
        return {}
    try:
        doc = yaml.safe_load(decision_contract_path.read_text(encoding="utf-8", errors="replace"))
    except Exception:
        return {}
    if not isinstance(doc, Mapping):
        return {}
    raw_pts = doc.get("pivotal_targets")
    out: dict[str, dict[str, Any]] = {}
    if isinstance(raw_pts, list):
        for it in raw_pts:
            if isinstance(it, Mapping) and str(it.get("target_id") or it.get("id") or "").strip():
                tid = str(it.get("target_id") or it.get("id")).strip()
                out[tid] = dict(it)
    elif isinstance(raw_pts, Mapping):
        for tid, it in raw_pts.items():
            if isinstance(it, Mapping):
                out[str(tid).strip()] = dict(it)
    return out


def _validate_convergence_block(conv: Mapping[str, Any]) -> dict[str, Any]:
    """Validate canonical `convergence` block (`full_train`, optional `folds`, `synthetic_recovery`)."""
    out: dict[str, Any] = {}
    for sec in ("full_train", "folds", "synthetic_recovery"):
        raw_sec = conv.get(sec)
        if raw_sec is None:
            continue
        if not isinstance(raw_sec, Mapping):
            raise TypeError(f"convergence.{sec} must be a mapping")
        sec_clean: dict[str, Any] = {}
        for k, v in raw_sec.items():
            if isinstance(v, Mapping):
                ent = dict(v)
                if "ess" in ent and ent["ess"] is not None:
                    ent["ess"] = _check_finite_float(ent["ess"], f"convergence.{sec}.{k}.ess")
                if "rhat_max" in ent and ent["rhat_max"] is not None:
                    ent["rhat_max"] = _check_finite_float(ent["rhat_max"], f"convergence.{sec}.{k}.rhat_max")
                if "pareto_k" in ent and ent["pareto_k"] is not None:
                    ent["pareto_k"] = _check_finite_float(ent["pareto_k"], f"convergence.{sec}.{k}.pareto_k")
                sec_clean[str(k)] = _sanitize_json_strict(ent, f"convergence.{sec}.{k}")
            else:
                sec_clean[str(k)] = _sanitize_json_strict(v, f"convergence.{sec}.{k}")
        out[sec] = sec_clean
    if "full_train" not in out:
        raise ValueError("convergence block must include a 'full_train' mapping with finite 'ess'")
    return out


def write_calibration_bundle(
    out_dir: str | Path,
    *,
    calibration: Mapping[str, Any],
    fit_rows: Sequence[Mapping[str, Any]],
    convergence: Mapping[str, Any] | None = None,
    pivotal_targets: Sequence[Mapping[str, Any]] | None = None,
    stream_metadata: Mapping[str, Any] | None = None,
    decision_contract_path: str | Path | None = None,
    include_draws_sha256: bool = True,
    allow_holdout: bool = False,
) -> dict[str, Any]:
    """Write canonical Stage-2a `calibration.json`, `calibration_fit.csv`, optional `pivotal_target_checks.json` & `stream_metadata.json`."""
    od = Path(out_dir)
    od.mkdir(parents=True, exist_ok=True)

    cal_doc = _sanitize_json_strict(dict(calibration), "calibration")
    cal_doc["schema_writer"] = SCHEMA_WRITER_TAG

    if convergence is not None:
        cal_doc["convergence"] = _validate_convergence_block(convergence)
    elif isinstance(cal_doc.get("convergence"), Mapping):
        cal_doc["convergence"] = _validate_convergence_block(cal_doc["convergence"])

    # Auto-derive canonical host-aligned stage2a_status when caller omits it so advisory memo ideals
    # do not accidentally self-sabotage Stage-2a admission (v4.8.2). Uses the verifier's active-arm &
    # disqualification rules so pre-unlock zero-weight rejected arms never block healthy active arms.
    if "stage2a_status" not in cal_doc and isinstance(cal_doc.get("convergence"), Mapping):
        ft = cal_doc["convergence"].get("full_train")
        if isinstance(ft, Mapping):
            from v3._verifier.calibration import (
                _extract_active_weight_map,
                _extract_primary_weight_map,
                _is_legit_disqualified,
                _unweighted_active_hyps,
            )

            w_map = _extract_active_weight_map(cal_doc)
            w_primary, is_mm_reg = _extract_primary_weight_map(cal_doc)
            unweighted_hyps = _unweighted_active_hyps(cal_doc)
            # Also collect pre-unlock rejected/discarded arm metadata from top-level hypothesis containers
            meta_by_hyp: dict[str, dict[str, Any]] = {}
            in_rej_hyps: set[str] = set()
            for map_k, is_rej in (
                ("hypotheses", False), ("models", False),
                ("rejected_hypotheses", True), ("discarded_hypotheses", True),
            ):
                cont = cal_doc.get(map_k)
                if isinstance(cont, Mapping):
                    for hk, hv in cont.items():
                        hkl = str(hk).strip().lower()
                        if hkl and isinstance(hv, Mapping):
                            if is_rej:
                                in_rej_hyps.add(hkl)
                            meta_by_hyp.setdefault(hkl, dict(hv))
                elif isinstance(cont, list):
                    for it in cont:
                        if isinstance(it, Mapping):
                            hkl = str(
                                it.get("hypothesis") or it.get("hypothesis_id") or it.get("model") or it.get("id") or it.get("name") or ""
                            ).strip().lower()
                            if hkl:
                                if is_rej:
                                    in_rej_hyps.add(hkl)
                                meta_by_hyp.setdefault(hkl, dict(it))

            ess_vals: list[float] = []
            rh_vals: list[float] = []
            if isinstance(ft.get("ess"), (int, float)) and not isinstance(ft.get("ess"), bool):
                ess_vals.append(float(ft["ess"]))
            if isinstance(ft.get("rhat_max"), (int, float)) and not isinstance(ft.get("rhat_max"), bool):
                rh_vals.append(float(ft["rhat_max"]))
            for fk, fv in ft.items():
                if not isinstance(fv, Mapping):
                    continue
                fkl = str(fk).strip().lower()
                merged_sub = {**meta_by_hyp.get(fkl, {}), **dict(fv)}
                if _is_legit_disqualified(
                    fkl, merged_sub, w_map,
                    w_primary=w_primary,
                    in_rejected_container=(fkl in in_rej_hyps),
                    in_hyp_container=True,
                    multi_model_reg_active=is_mm_reg,
                    unweighted_active_hyps=unweighted_hyps,
                ):
                    continue
                if isinstance(fv.get("ess"), (int, float)) and not isinstance(fv.get("ess"), bool):
                    ess_vals.append(float(fv["ess"]))
                if isinstance(fv.get("rhat_max"), (int, float)) and not isinstance(fv.get("rhat_max"), bool):
                    rh_vals.append(float(fv["rhat_max"]))
            blockers: list[str] = []
            caveats: list[str] = []
            if cal_doc.get("degenerate") is True:
                blockers.append("degenerate posterior (zero mass)")
            if ess_vals and min(ess_vals) < 50.0:
                blockers.append(f"full-train min ESS={min(ess_vals):.1f} (<50 hard floor)")
            elif ess_vals and min(ess_vals) < 300.0:
                caveats.append(f"moderate full-train ESS={min(ess_vals):.1f} (<300 target)")
            if rh_vals and max(rh_vals) > 1.20:
                blockers.append(f"full-train max R-hat={max(rh_vals):.4f} (>1.20 hard ceiling)")
            elif rh_vals and max(rh_vals) > 1.05:
                caveats.append(f"borderline full-train R-hat={max(rh_vals):.4f} (>1.05, <=1.20)")
            cal_doc["stage2a_status"] = {
                "ready_for_policy_runs": not blockers,
                "acceptance_gates_cleared": not blockers,
                "status": "ready" if not blockers else "not_ready",
                "blockers": blockers,
                "caveats": caveats,
            }

    draws_hashes: dict[str, str] = {}
    if include_draws_sha256:
        from v3.lib.calib import compute_posterior_draws_sha256

        draws_hashes = compute_posterior_draws_sha256(od)
        if draws_hashes:
            cal_doc["posterior_draws_sha256"] = draws_hashes

    cal_json_p = _write_json_atomic(od / "calibration.json", cal_doc)

    fit_cols, norm_fit_rows = _normalize_fit_rows(fit_rows, allow_holdout=allow_holdout, holdout_only=False)
    fit_csv_p = _write_csv_atomic(od / "calibration_fit.csv", fit_cols, norm_fit_rows)

    piv_p: Path | None = None
    if pivotal_targets is not None:
        dc_p = Path(decision_contract_path) if decision_contract_path is not None else None
        anchors = _load_contract_pivotal_anchors(dc_p)
        clean_targets: list[dict[str, Any]] = []
        for idx, raw_t in enumerate(pivotal_targets):
            if not isinstance(raw_t, Mapping):
                raise TypeError(f"pivotal_targets[{idx}] must be a mapping")
            t = _sanitize_json_strict(dict(raw_t), f"pivotal_targets[{idx}]")
            tid = str(t.get("target_id") or t.get("id") or "").strip()
            if not tid:
                raise ValueError(f"pivotal_targets[{idx}] missing non-empty 'target_id'")
            t["target_id"] = tid
            if tid in anchors:
                anc = anchors[tid]
                if "observed_anchor" not in t and "observed_anchor" in anc:
                    t["observed_anchor"] = _sanitize_json_strict(anc["observed_anchor"], f"anchors.{tid}")
                if "acceptance_band" not in t and "acceptance_band" in anc:
                    t["acceptance_band"] = _sanitize_json_strict(anc["acceptance_band"], f"anchors.{tid}")
            clean_targets.append(t)
        all_passed = all(bool(t.get("passed", t.get("pass", True))) for t in clean_targets) if clean_targets else True
        piv_p = _write_json_atomic(
            od / "pivotal_target_checks.json",
            {"schema_writer": SCHEMA_WRITER_TAG, "all_passed": all_passed, "targets": clean_targets},
        )

    sm_p: Path | None = None
    if stream_metadata is not None:
        sm_doc = _sanitize_json_strict(dict(stream_metadata), "stream_metadata")
        sm_doc.setdefault("schema", 1)
        sm_p = _write_json_atomic(od / "stream_metadata.json", sm_doc)

    return {
        "calibration_json": str(cal_json_p),
        "calibration_fit_csv": str(fit_csv_p),
        "pivotal_target_checks_json": str(piv_p) if piv_p else None,
        "stream_metadata_json": str(sm_p) if sm_p else None,
        "posterior_draws_sha256": draws_hashes,
        "n_fit_rows": len(norm_fit_rows),
    }


def write_holdout_eval(
    out_dir: str | Path,
    *,
    summary: Mapping[str, Any],
    fit_rows: Sequence[Mapping[str, Any]] | None = None,
    program_conditioned: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Write Stage-2b post-unlock holdout scoring exclusively to `output/holdout_eval.json` and `output/holdout_fit.csv`."""
    od = Path(out_dir)
    od.mkdir(parents=True, exist_ok=True)

    doc = _sanitize_json_strict(dict(summary), "holdout_eval")
    doc["schema_writer"] = SCHEMA_WRITER_TAG
    if program_conditioned is not None:
        doc["program_conditioned"] = _sanitize_json_strict(dict(program_conditioned), "program_conditioned")
    eval_p = _write_json_atomic(od / "holdout_eval.json", doc)

    fit_p: Path | None = None
    n_rows = 0
    if fit_rows is not None:
        fit_cols, norm_rows = _normalize_fit_rows(fit_rows, allow_holdout=True, holdout_only=True)
        fit_p = _write_csv_atomic(od / "holdout_fit.csv", fit_cols, norm_rows)
        n_rows = len(norm_rows)

    return {
        "holdout_eval_json": str(eval_p),
        "holdout_fit_csv": str(fit_p) if fit_p else None,
        "n_fit_rows": n_rows,
    }


def _validate_scenarios_rows(scenarios: Sequence[Mapping[str, Any]]) -> tuple[list[str], list[dict[str, Any]]]:
    if not scenarios:
        raise ValueError("scenarios must be non-empty")
    cols: list[str] = []
    seen_cols: set[str] = set()
    clean_rows: list[dict[str, Any]] = []
    for idx, raw in enumerate(scenarios):
        if not isinstance(raw, Mapping):
            raise TypeError(f"scenarios[{idx}] must be a mapping")
        row = dict(raw)
        for k, v in row.items():
            ks = str(k)
            if ks not in seen_cols:
                seen_cols.add(ks)
                cols.append(ks)
            if isinstance(v, float) and not math.isfinite(v):
                raise ValueError(f"scenarios[{idx}][{ks!r}] is non-finite ({v!r})")
        val = _opt_finite_float(row.get("value") if "value" in row else row.get("point"), f"scenarios[{idx}].value")
        lo = _opt_finite_float(row.get("ci_low") if "ci_low" in row else row.get("lower"), f"scenarios[{idx}].ci_low")
        hi = _opt_finite_float(row.get("ci_high") if "ci_high" in row else row.get("upper"), f"scenarios[{idx}].ci_high")
        if lo is not None and hi is not None and lo > hi + 1e-9:
            raise ValueError(f"scenarios[{idx}] has inverted CI bounds ci_low={lo} > ci_high={hi}")
        if val is not None and lo is not None and hi is not None and not (lo - 1e-9 <= val <= hi + 1e-9):
            raise ValueError(f"scenarios[{idx}] point/value={val} outside [ci_low={lo}, ci_high={hi}]")
        clean_rows.append(row)
    return cols, clean_rows


def write_policy_bundle(
    out_dir: str | Path,
    *,
    scenarios: Sequence[Mapping[str, Any]],
    answer: Mapping[str, Any],
    sensitivity: Mapping[str, Any] | None = None,
    model_spec: Mapping[str, Any] | None = None,
    claim_provenance: Mapping[str, Any] | Sequence[Mapping[str, Any]] | None = None,
    bibliography: Sequence[Mapping[str, Any]] | Mapping[str, Any] | None = None,
    app_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Write validated Stage-2b `scenarios.csv`, `answer.json`, and optional `sensitivity.json`, `model_spec.yaml`, `claim_provenance.json`, `bibliography.json`."""
    od = Path(out_dir)
    od.mkdir(parents=True, exist_ok=True)
    app_p = Path(app_dir) if app_dir is not None else od.parent

    scen_cols, clean_scen = _validate_scenarios_rows(scenarios)
    scen_p = _write_csv_atomic(od / "scenarios.csv", scen_cols, clean_scen)

    ans_doc = _sanitize_json_strict(dict(answer), "answer")
    ans_doc["schema_writer"] = SCHEMA_WRITER_TAG
    # Auto-sync authoritative holdout_looks from holdout_seal_audit.json if present and absent in answer
    audit_p = od / "holdout_seal_audit.json"
    if audit_p.is_file() and not audit_p.is_symlink():
        try:
            sa = json.loads(audit_p.read_text(encoding="utf-8", errors="replace"))
            if isinstance(sa, dict) and isinstance(sa.get("holdout_looks"), int) and "holdout_looks" not in ans_doc:
                ans_doc["holdout_looks"] = int(sa["holdout_looks"])
        except Exception:
            pass
    ans_p = _write_json_atomic(od / "answer.json", ans_doc)

    sens_p: Path | None = None
    if sensitivity is not None:
        sens_doc = _sanitize_json_strict(dict(sensitivity), "sensitivity")
        sens_doc["schema_writer"] = SCHEMA_WRITER_TAG
        sens_p = _write_json_atomic(od / "sensitivity.json", sens_doc)

    spec_p: Path | None = None
    if model_spec is not None:
        spec_doc = _sanitize_json_strict(dict(model_spec), "model_spec")
        if "calibrated_parameters" not in spec_doc and (od / "calibration.json").is_file():
            try:
                cal_d = json.loads((od / "calibration.json").read_text(encoding="utf-8", errors="replace"))
                if isinstance(cal_d, dict) and isinstance(cal_d.get("params"), dict):
                    spec_doc["calibrated_parameters"] = cal_d["params"]
            except Exception:
                pass
        spec_p = od / "model_spec.yaml"
        atomic_write_text(spec_p, yaml.safe_dump(spec_doc, sort_keys=False))

    cp_p: Path | None = None
    if claim_provenance is not None:
        if isinstance(claim_provenance, Sequence) and not isinstance(claim_provenance, (str, bytes)):
            claims_map: dict[str, Any] = {}
            for idx, item in enumerate(claim_provenance):
                if not isinstance(item, Mapping):
                    raise TypeError(f"claim_provenance[{idx}] must be a mapping")
                cid = str(item.get("claim_id") or item.get("id") or f"claim_{idx + 1}").strip()
                claims_map[cid] = _sanitize_json_strict(dict(item), f"claim_provenance[{idx}]")
            cp_doc: dict[str, Any] = {"schema_writer": SCHEMA_WRITER_TAG, "claims": claims_map}
        elif isinstance(claim_provenance, Mapping):
            raw_cp = _sanitize_json_strict(dict(claim_provenance), "claim_provenance")
            cp_doc = raw_cp if "claims" in raw_cp else {"schema_writer": SCHEMA_WRITER_TAG, "claims": raw_cp}
            cp_doc["schema_writer"] = SCHEMA_WRITER_TAG
        else:
            raise TypeError("claim_provenance must be a mapping or sequence of mappings")
        cp_p = _write_json_atomic(od / "claim_provenance.json", cp_doc)

    bib_p: Path | None = None
    if bibliography is not None:
        bib_clean = _sanitize_json_strict(bibliography, "bibliography")
        bib_p = _write_json_atomic(od / "bibliography.json", bib_clean)

    _ = app_p  # retained for future contract cross-reference hooks
    return {
        "scenarios_csv": str(scen_p),
        "answer_json": str(ans_p),
        "sensitivity_json": str(sens_p) if sens_p else None,
        "model_spec_yaml": str(spec_p) if spec_p else None,
        "claim_provenance_json": str(cp_p) if cp_p else None,
        "bibliography_json": str(bib_p) if bib_p else None,
        "n_scenarios": len(clean_scen),
    }


__all__ = [
    "SCHEMA_WRITER_TAG",
    "CouplingProbeResult",
    "write_calibration_bundle",
    "write_holdout_eval",
    "write_policy_bundle",
]
