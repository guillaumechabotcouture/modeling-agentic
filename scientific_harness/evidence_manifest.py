"""Domain-agnostic Evidence Manifest, Data-Provenance & Reuse Auditing.

Zero domain literals. Portable directly into any epidemiological modeling harness.
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Mapping

import numpy as np

VALID_ROLES = frozenset({"Fit", "Given", "Joint", "Input", "Check", "Unresolved", "None"})


@dataclass(frozen=True)
class EvidenceSourceSpec:
    """Declares a single empirical data source, its builder origin, and its role across model blocks."""

    source_id: str
    description: str
    raw_origin: str
    builder_script: str
    cutoff_column: str
    roles_by_block: dict[str, str]
    reuses_records_from: tuple[str, ...] = ()
    development_informed_notes: str = ""


@dataclass
class EvidenceManifest:
    """Complete source-to-block provenance map verified before fitting."""

    study_name: str
    blocks: tuple[str, ...]
    sources: list[EvidenceSourceSpec] = field(default_factory=list)

    def validate(self) -> dict[str, Any]:
        errors: list[str] = []
        warnings: list[str] = []
        reused_pairs: list[dict[str, str]] = []
        dev_informed: list[dict[str, str]] = []

        seen_ids: set[str] = set()
        for src in self.sources:
            if not src.source_id.strip():
                errors.append("Blank source_id encountered")
            elif src.source_id in seen_ids:
                errors.append(f"Duplicate source_id: {src.source_id}")
            seen_ids.add(src.source_id)
            if not src.raw_origin.strip():
                errors.append(f"{src.source_id}: blank raw_origin")
            if not src.cutoff_column.strip():
                errors.append(f"{src.source_id}: blank cutoff_column")
            if not src.roles_by_block:
                errors.append(f"{src.source_id}: empty roles_by_block")
            for blk, role in src.roles_by_block.items():
                if blk not in self.blocks:
                    errors.append(f"{src.source_id}: unknown block '{blk}'")
                if role not in VALID_ROLES:
                    errors.append(f"{src.source_id}: invalid role '{role}' for block '{blk}'")

        fit_like = {"Fit", "Joint", "Given"}
        for src in self.sources:
            roles_list = list(src.roles_by_block.values())
            roles_vals = set(roles_list)
            # Hard error: holdout contamination (same empirical source used for BOTH fitting AND holdout Check!)
            if "Check" in roles_vals and bool(roles_vals & fit_like):
                errors.append(
                    f"{src.source_id}: holdout contamination — same source has both Fit/Joint/Given and Check roles"
                )
            if "Unresolved" in roles_vals:
                warnings.append(f"{src.source_id}: contains Unresolved block role")
            if "Input" in roles_vals and bool(roles_vals & fit_like):
                reused_pairs.append({
                    "source_id": src.source_id,
                    "detail": (
                        "Same source enters both Input and Fit/Joint/Given blocks; "
                        "requires paired draw propagation to prevent double-counting."
                    ),
                })
            if sum(1 for r in roles_list if r in fit_like) >= 2:
                reused_pairs.append({
                    "source_id": src.source_id,
                    "detail": (
                        "Same source enters multiple Fit/Joint/Given blocks; "
                        "requires explicit cut boundary or single-count factorization."
                    ),
                })
            for parent_id in src.reuses_records_from:
                if parent_id == src.source_id:
                    errors.append(f"{src.source_id}: self-referential reuses_records_from")
                elif parent_id not in seen_ids:
                    errors.append(f"{src.source_id}: unknown reuses_records_from parent '{parent_id}'")
                else:
                    reused_pairs.append({
                        "source_id": src.source_id,
                        "parent_source_id": parent_id,
                        "detail": (
                            f"Shares empirical records with '{parent_id}'; "
                            "enforce joint bootstrap / single-count factorization."
                        ),
                    })
            if src.development_informed_notes.strip():
                dev_informed.append({
                    "source_id": src.source_id,
                    "note": src.development_informed_notes.strip(),
                })
                warnings.append(f"{src.source_id} flagged as development-informed: {src.development_informed_notes}")

        return {
            "pass": len(errors) == 0,
            "errors": errors,
            "warnings": warnings,
            "reused_record_flags": reused_pairs,
            "development_informed_flags": dev_informed,
            "n_sources": len(self.sources),
        }

    def to_markdown_matrix(self) -> str:
        hdr = "| Source ID | " + " | ".join(self.blocks) + " | Notes |"
        sep = "|---|" + "|".join([":---:"] * len(self.blocks)) + "|---|"
        rows = [hdr, sep]
        for s in self.sources:
            cells = [s.roles_by_block.get(b, "—") for b in self.blocks]
            notes: list[str] = []
            if s.development_informed_notes.strip():
                notes.append(s.development_informed_notes.strip())
            if s.reuses_records_from:
                notes.append(f"Shares records with {', '.join(s.reuses_records_from)}")
            rows.append(f"| `{s.source_id}` | " + " | ".join(cells) + f" | {'; '.join(notes)} |")
        return "\n".join(rows)

    def to_dict(self) -> dict[str, Any]:
        return {
            "study_name": self.study_name,
            "blocks": list(self.blocks),
            "sources": [asdict(s) for s in self.sources],
            "audit": self.validate(),
        }


def _update_hash_value(h: Any, v: Any, ctx: str) -> None:
    """Recursively hash supported deterministic scientific data types (strict, no truncated str fallback)."""
    if v is None or isinstance(v, (bool, int, float, str)):
        jb = json.dumps(v, sort_keys=True, allow_nan=False).encode("utf-8")
        h.update(f"P:{type(v).__name__}:{len(jb)}:".encode("ascii"))
        h.update(jb)
        return
    if isinstance(v, (bytes, bytearray)):
        h.update(f"B:{len(v)}:".encode("ascii"))
        h.update(v)
        return
    if isinstance(v, np.generic):
        _update_hash_value(h, v.item(), ctx)
        return
    if isinstance(v, np.ndarray):
        h.update(f"A:{v.dtype.str}:{v.shape}:".encode("ascii"))
        if v.dtype == object:
            for idx, item in enumerate(v.ravel()):
                _update_hash_value(h, item, f"{ctx}[{idx}]")
        else:
            raw = np.ascontiguousarray(v).tobytes()
            h.update(f"{len(raw)}:".encode("ascii"))
            h.update(raw)
        return
    # Pandas DataFrame / Series support without hard-importing pandas
    mod = type(v).__module__
    if mod.startswith("pandas.") and hasattr(v, "to_numpy"):
        h.update(f"PD:{type(v).__name__}:".encode("ascii"))
        if hasattr(v, "columns"):
            _update_hash_value(h, list(v.columns), f"{ctx}.columns")
        if hasattr(v, "index"):
            _update_hash_value(h, v.index.to_numpy(), f"{ctx}.index")
        _update_hash_value(h, v.to_numpy(), f"{ctx}.values")
        return
    if isinstance(v, (list, tuple)):
        h.update(f"L:{type(v).__name__}:{len(v)}:".encode("ascii"))
        for idx, item in enumerate(v):
            _update_hash_value(h, item, f"{ctx}[{idx}]")
        return
    if isinstance(v, Mapping):
        items = sorted(((str(k), val) for k, val in v.items()), key=lambda kv: kv[0])
        h.update(f"M:{len(items)}:".encode("ascii"))
        for k, val in items:
            _update_hash_value(h, k, f"{ctx}.key")
            _update_hash_value(h, val, f"{ctx}[{k}]")
        return
    raise TypeError(f"Unsupported non-deterministic type `{type(v).__name__}` in hash_array_bundle at `{ctx}`")


def hash_array_bundle(bundle: Mapping[str, Any], keys: tuple[str, ...]) -> str:
    """Compute strict, collision-resistant SHA-256 digest of numeric/tabular training inputs."""
    h = hashlib.sha256()
    for k in sorted(keys):
        kb = k.encode("utf-8")
        h.update(f"K:{len(kb)}:".encode("ascii"))
        h.update(kb)
        _update_hash_value(h, bundle[k], k)
    return h.hexdigest()


def scan_builder_for_suspicious_overrides(script_path: Path, banned_comment_patterns: tuple[str, ...]) -> list[dict[str, Any]]:
    """Static provenance scanner flagging hardcoded evaluation-target overrides inside data-prep scripts."""
    if not script_path.is_file():
        raise FileNotFoundError(f"Builder script not found for provenance scan: {script_path}")
    hits: list[dict[str, Any]] = []
    lines = script_path.read_text(encoding="utf-8", errors="replace").splitlines()
    for idx, ln in enumerate(lines, 1):
        for pat in banned_comment_patterns:
            if re.search(pat, ln, flags=re.IGNORECASE):
                hits.append({"file": str(script_path.name), "line": idx, "pattern": pat, "text": ln.strip()[:140]})
    return hits
