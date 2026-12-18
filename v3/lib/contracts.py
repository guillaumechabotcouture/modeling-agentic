"""Typed loader for `intervention_contract.yaml` shared across model builders and verifier."""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

import yaml


def _opt_pos_float(val: Any) -> float | None:
    if isinstance(val, bool) or val is None:
        return None
    try:
        fv = float(val)
    except (TypeError, ValueError):
        return None
    return fv if (math.isfinite(fv) and fv >= 0.0) else None


@dataclass(frozen=True)
class InterventionLeverSpec:
    """Normalized specification for one contracted policy lever/intervention."""

    lever_id: str
    description: str = ""
    unit_cost_usd: float | None = None
    max_people_per_unit: float | None = None
    specificity: float | None = None
    raw: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class InterventionContract:
    """Typed representation of `intervention_contract.yaml`."""

    path: Path
    study_phase: str
    levers: dict[str, InterventionLeverSpec]
    unblinded_anchors: tuple[str, ...] = ()
    raw: dict[str, Any] = field(default_factory=dict)

    def lever_ids(self) -> list[str]:
        return sorted(self.levers.keys())

    def unit_cost(self, lever_id: str) -> float | None:
        spec = self.levers.get(lever_id)
        return spec.unit_cost_usd if spec is not None else None

    def capacity_limit(self, lever_id: str) -> float | None:
        spec = self.levers.get(lever_id)
        return spec.max_people_per_unit if spec is not None else None

    def specificity(self, lever_id: str) -> float | None:
        spec = self.levers.get(lever_id)
        return spec.specificity if spec is not None else None

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": str(self.path),
            "study_phase": self.study_phase,
            "levers": {
                k: {
                    "lever_id": v.lever_id,
                    "description": v.description,
                    "unit_cost_usd": v.unit_cost_usd,
                    "max_people_per_unit": v.max_people_per_unit,
                    "specificity": v.specificity,
                }
                for k, v in sorted(self.levers.items())
            },
            "unblinded_anchors": list(self.unblinded_anchors),
        }


def load_intervention_contract(path_or_app_dir: str | Path) -> InterventionContract | None:
    """Load and normalize `intervention_contract.yaml` from a file path or `app_dir`; return None if absent."""
    p = Path(path_or_app_dir)
    if p.is_dir():
        p = p / "intervention_contract.yaml"
    if not p.is_file() or p.is_symlink():
        return None
    raw_doc = yaml.safe_load(p.read_text(encoding="utf-8", errors="replace"))
    if not isinstance(raw_doc, Mapping):
        raise ValueError(f"intervention_contract.yaml must parse to a YAML mapping, got {type(raw_doc).__name__}")
    doc = dict(raw_doc)
    study_phase = str(doc.get("study_phase") or "").strip().lower()

    ho = doc.get("phase2_recalibration_handoff")
    anchors: list[str] = []
    if isinstance(ho, Mapping) and isinstance(ho.get("unblinded_anchors"), list):
        anchors = [str(a).strip() for a in ho["unblinded_anchors"] if isinstance(a, str) and a.strip()]

    levers: dict[str, InterventionLeverSpec] = {}
    raw_ints = doc.get("interventions") or doc.get("levers") or doc.get("policy_levers")
    items: list[tuple[str, Mapping[str, Any]]] = []
    if isinstance(raw_ints, list):
        for idx, it in enumerate(raw_ints):
            if isinstance(it, Mapping):
                lid = str(it.get("lever_id") or it.get("id") or it.get("name") or "").strip()
                if not lid:
                    raise ValueError(f"intervention_contract.yaml interventions[{idx}] missing 'id'/'lever_id'")
                items.append((lid, it))
    elif isinstance(raw_ints, Mapping):
        for k, v in raw_ints.items():
            lid = str(k).strip()
            if lid and isinstance(v, Mapping):
                items.append((lid, v))

    for lid, it in items:
        cost = _opt_pos_float(
            it.get("unit_cost_usd")
            if it.get("unit_cost_usd") is not None
            else (it.get("unit_cost") if it.get("unit_cost") is not None else it.get("cost_per_unit_usd"))
        )
        cap = _opt_pos_float(
            it.get("max_people_per_unit")
            if it.get("max_people_per_unit") is not None
            else (it.get("people_per_unit") if it.get("people_per_unit") is not None else it.get("max_treated_per_billed_unit"))
        )
        spec = _opt_pos_float(it.get("specificity"))
        levers[lid] = InterventionLeverSpec(
            lever_id=lid,
            description=str(it.get("description") or it.get("label") or "").strip(),
            unit_cost_usd=cost,
            max_people_per_unit=cap,
            specificity=spec,
            raw=dict(it),
        )

    return InterventionContract(
        path=p.resolve(),
        study_phase=study_phase,
        levers=levers,
        unblinded_anchors=tuple(anchors),
        raw=doc,
    )


__all__ = [
    "InterventionContract",
    "InterventionLeverSpec",
    "load_intervention_contract",
]
