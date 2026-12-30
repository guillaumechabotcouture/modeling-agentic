"""Domain-agnostic Evidence Manifest, Data-Provenance & Reuse Auditing.

Zero domain literals. Portable directly into any epidemiological modeling harness.
"""
from __future__ import annotations

import hashlib
import math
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
        by_id: dict[str, EvidenceSourceSpec] = {}
        for src in self.sources:
            if not src.source_id.strip():
                errors.append("Blank source_id encountered")
            elif src.source_id in seen_ids:
                errors.append(f"Duplicate source_id: {src.source_id}")
            seen_ids.add(src.source_id)
            by_id[src.source_id] = src
            if not src.raw_origin.strip():
                errors.append(f"{src.source_id}: blank raw_origin")
            if not src.builder_script.strip():
                errors.append(f"{src.source_id}: blank builder_script")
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
        # Build undirected reuse adjacency graph to detect direct AND transitive holdout contamination!
        adj: dict[str, set[str]] = {sid: set() for sid in seen_ids}
        for src in self.sources:
            roles_list = list(src.roles_by_block.values())
            roles_vals = set(roles_list)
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
                    adj[src.source_id].add(parent_id)
                    adj[parent_id].add(src.source_id)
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

        # Connected-component check: any Check source sharing records (directly or transitively) with a Fit source fails!
        visited: set[str] = set()
        for sid in sorted(seen_ids):
            if sid in visited:
                continue
            comp: list[str] = []
            stack = [sid]
            visited.add(sid)
            while stack:
                cur = stack.pop()
                comp.append(cur)
                for nxt in adj.get(cur, ()):
                    if nxt not in visited:
                        visited.add(nxt)
                        stack.append(nxt)
            if len(comp) >= 2:
                check_nodes = sorted(s for s in comp if "Check" in set(by_id[s].roles_by_block.values()))
                fit_nodes = sorted(s for s in comp if bool(set(by_id[s].roles_by_block.values()) & fit_like))
                if check_nodes and fit_nodes:
                    errors.append(
                        f"Transitive holdout contamination via reuses_records_from: "
                        f"Check source(s) {check_nodes} share records with Fit/Joint/Given source(s) {fit_nodes}"
                    )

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


def _is_pandas_obj(v: Any) -> bool:
    mod = type(v).__module__
    return (mod == "pandas" or mod.startswith("pandas.")) and hasattr(v, "to_numpy")


def _hash_pandas_series_values(h: Any, ser: Any, ctx: str) -> None:
    """Hash Series/column preserving nullable extension dtypes (e.g. Int64) without float64 downcast."""
    h.update(f"DTYPE:{str(ser.dtype)}:".encode("ascii"))
    arr = getattr(ser, "array", None)
    if arr is not None and hasattr(arr, "_data") and hasattr(arr, "_mask"):
        mask = np.asarray(arr._mask, dtype=bool)
        data = np.asarray(arr._data)
        # Canonicalize masked slots so arbitrary garbage bytes under pd.NA never cause false diffs!
        clean_data = np.where(mask, data.dtype.type(0), data) if data.dtype.kind in ("i", "u", "f", "b") else data
        h.update(b"MASKED:")
        _update_hash_value(h, clean_data, f"{ctx}.data")
        _update_hash_value(h, mask, f"{ctx}.mask")
    elif not isinstance(getattr(ser, "dtype", None), np.dtype):
        _update_hash_value(h, ser.to_numpy(dtype=object), f"{ctx}.obj")
    else:
        _update_hash_value(h, ser.to_numpy(), f"{ctx}.vals")


def _update_hash_value(h: Any, v: Any, ctx: str) -> None:
    """Recursively hash supported deterministic scientific data types (strict, no truncated str fallback)."""
    if v is None:
        h.update(b"N:")
        return
    if isinstance(v, bool):
        h.update(b"BOOL:1:" if v else b"BOOL:0:")
        return
    if isinstance(v, int):
        ib = str(v).encode("ascii")
        h.update(f"INT:{len(ib)}:".encode("ascii"))
        h.update(ib)
        return
    if isinstance(v, float):
        if math.isnan(v):
            h.update(b"FLT:NaN:")
        elif math.isinf(v):
            h.update(b"FLT:+Inf:" if v > 0 else b"FLT:-Inf:")
        else:
            raw_f = np.float64(v).tobytes()
            h.update(b"FLT:8:")
            h.update(raw_f)
        return
    if isinstance(v, str):
        sb = v.encode("utf-8")
        h.update(f"STR:{len(sb)}:".encode("ascii"))
        h.update(sb)
        return
    if isinstance(v, (bytes, bytearray)):
        h.update(f"B:{len(v)}:".encode("ascii"))
        h.update(v)
        return
    if isinstance(v, np.generic):
        h.update(f"NP:{v.dtype.str}:".encode("ascii"))
        if v.dtype == object:
            _update_hash_value(h, v.item(), ctx)
        else:
            raw = v.tobytes()
            h.update(f"{len(raw)}:".encode("ascii"))
            h.update(raw)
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
    # Pandas DataFrame / Series (compatible with pandas 2.x and 3.x; hashes column-by-column preserving dtypes!)
    if _is_pandas_obj(v):
        cls_name = type(v).__name__
        h.update(f"PD:{cls_name}:".encode("ascii"))
        if hasattr(v, "index"):
            _update_hash_value(h, v.index.to_numpy(), f"{ctx}.index")
        if hasattr(v, "columns"):
            cols = list(v.columns)
            h.update(f"COLS:{len(cols)}:".encode("ascii"))
            for ci, col in enumerate(cols):
                _update_hash_value(h, col, f"{ctx}.col[{ci}]")
                _hash_pandas_series_values(h, v.iloc[:, ci], f"{ctx}.col[{ci}]")
        else:
            _hash_pandas_series_values(h, v, ctx)
        return
    # Handle pandas NA / NaT cleanly without hard-importing pandas
    if type(v).__module__.startswith("pandas") and type(v).__name__ in ("NAType", "NaTType"):
        h.update(f"PDNA:{type(v).__name__}:".encode("ascii"))
        return
    if isinstance(v, (list, tuple)):
        h.update(f"L:{type(v).__name__}:{len(v)}:".encode("ascii"))
        for idx, item in enumerate(v):
            _update_hash_value(h, item, f"{ctx}[{idx}]")
        return
    if isinstance(v, Mapping):
        # Preserve exact key types via deterministic (type_name, repr) sort + typed key hashing
        items = sorted(v.items(), key=lambda kv: (type(kv[0]).__name__, repr(kv[0])))
        h.update(f"M:{len(items)}:".encode("ascii"))
        for k, val in items:
            _update_hash_value(h, k, f"{ctx}.key")
            _update_hash_value(h, val, f"{ctx}[{k!r}]")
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
