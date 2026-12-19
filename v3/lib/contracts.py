"""Typed loader for `intervention_contract.yaml` shared across model builders and verifier."""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

import yaml


_MISSING_NUM_STRS = frozenset({"", "na", "n/a", "null", "none"})


def _opt_float(val: Any, *, min_val: float = 0.0, strict_min: bool = False, max_val: float | None = None) -> float | None:
    if isinstance(val, bool) or val is None:
        return None
    if isinstance(val, str):
        s = val.strip().replace(",", "")
        if s.lower() in _MISSING_NUM_STRS:
            return None
        val = s
    try:
        fv = float(val)
    except (TypeError, ValueError, OverflowError):
        return None
    if not math.isfinite(fv) or (fv <= min_val if strict_min else fv < min_val) or (max_val is not None and fv > max_val):
        return None
    return fv


def _first_present(mapping: Mapping[str, Any], *keys: str) -> Any:
    return next((mapping[k] for k in keys if mapping.get(k) is not None), None)


@dataclass(frozen=True)
class InterventionLeverSpec:
    """Normalized specification for one contracted policy lever/intervention."""

    lever_id: str
    description: str = ""
    unit_cost: float | None = None
    persons_per_billed_unit: float | None = None
    specificity: float | None = None
    raw: dict[str, Any] = field(default_factory=dict)

    def __init__(
        self,
        lever_id: str,
        description: str = "",
        unit_cost: float | None = None,
        persons_per_billed_unit: float | None = None,
        specificity: float | None = None,
        raw: dict[str, Any] | None = None,
        *,
        unit_cost_usd: float | None = None,
        max_people_per_unit: float | None = None,
    ) -> None:
        object.__setattr__(self, "lever_id", lever_id)
        object.__setattr__(self, "description", description)
        object.__setattr__(self, "unit_cost", unit_cost if unit_cost is not None else unit_cost_usd)
        object.__setattr__(
            self,
            "persons_per_billed_unit",
            persons_per_billed_unit if persons_per_billed_unit is not None else max_people_per_unit,
        )
        object.__setattr__(self, "specificity", specificity)
        object.__setattr__(self, "raw", dict(raw) if raw is not None else {})

    @property
    def unit_cost_usd(self) -> float | None:
        return self.unit_cost

    @property
    def max_people_per_unit(self) -> float | None:
        return self.persons_per_billed_unit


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
        return spec.unit_cost if spec is not None else None

    def persons_per_billed_unit(self, lever_id: str) -> float | None:
        spec = self.levers.get(lever_id)
        return spec.persons_per_billed_unit if spec is not None else None

    def capacity_limit(self, lever_id: str) -> float | None:
        return self.persons_per_billed_unit(lever_id)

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
                    "unit_cost": v.unit_cost,
                    "persons_per_billed_unit": v.persons_per_billed_unit,
                    "unit_cost_usd": v.unit_cost,
                    "max_people_per_unit": v.persons_per_billed_unit,
                    "specificity": v.specificity,
                }
                for k, v in sorted(self.levers.items())
            },
            "unblinded_anchors": list(self.unblinded_anchors),
        }


def load_intervention_contract(
    path_or_app_dir: str | Path,
    *,
    strict_canonical: bool = False,
) -> InterventionContract | None:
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
    anchors = (
        [str(a).strip() for a in ho["unblinded_anchors"] if isinstance(a, str) and a.strip()]
        if isinstance(ho, Mapping) and isinstance(ho.get("unblinded_anchors"), list)
        else []
    )

    levers: dict[str, InterventionLeverSpec] = {}
    raw_ints = doc.get("interventions") if strict_canonical else (doc.get("interventions") or doc.get("levers") or doc.get("policy_levers"))
    items: list[tuple[str, Mapping[str, Any]]] = []
    if isinstance(raw_ints, list):
        for idx, it in enumerate(raw_ints):
            if isinstance(it, Mapping):
                raw_lid = it.get("lever_id") or it.get("id") or (None if strict_canonical else it.get("name"))
                if strict_canonical:
                    lid = raw_lid.strip() if isinstance(raw_lid, str) else ""
                else:
                    lid = str(raw_lid).strip() if (raw_lid is not None and not isinstance(raw_lid, bool)) else ""
                if not lid:
                    if strict_canonical:
                        continue
                    raise ValueError(f"intervention_contract.yaml interventions[{idx}] missing 'id'/'lever_id'")
                items.append((lid, it))
    elif isinstance(raw_ints, Mapping):
        for k, v in raw_ints.items():
            if isinstance(k, str) and k.strip() and isinstance(v, Mapping):
                items.append((k.strip(), v))

    cost_keys = ("unit_cost",) if strict_canonical else ("unit_cost", "unit_cost_usd", "cost_per_unit_usd")
    ppu_keys = (
        ("persons_per_billed_unit",)
        if strict_canonical
        else ("persons_per_billed_unit", "max_people_per_unit", "people_per_unit", "max_treated_per_billed_unit")
    )
    for lid, it in items:
        cost = _opt_float(_first_present(it, *cost_keys), min_val=0.0)
        ppu = _opt_float(_first_present(it, *ppu_keys), min_val=0.0, strict_min=True)
        spec = _opt_float(_first_present(it, "specificity", "test_specificity"), min_val=0.0, max_val=1.0)
        prev = levers.get(lid)
        levers[lid] = InterventionLeverSpec(
            lever_id=lid,
            description=str(it.get("description") or it.get("label") or "").strip(),
            unit_cost=cost if cost is not None else (prev.unit_cost if prev is not None else None),
            persons_per_billed_unit=ppu if ppu is not None else (prev.persons_per_billed_unit if prev is not None else None),
            specificity=spec if spec is not None else (prev.specificity if prev is not None else None),
            raw=dict(it),
        )

    return InterventionContract(path=p.resolve(), study_phase=study_phase, levers=levers, unblinded_anchors=tuple(anchors), raw=doc)


__all__ = [
    "InterventionContract",
    "InterventionLeverSpec",
    "load_intervention_contract",
]
