"""Secret-scrubbed, holdout-seal-safe `.zip` run bundle exporter (`pack_run_bundle`)."""
from __future__ import annotations

import csv
import gzip
import json
import os
import re
import tempfile
import time
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Any

from v3._dashboard.common import (
    _BUNDLE_SECRET_NAMES,
    _BUNDLE_SECRET_SUFS,
    _HOLDOUT_DATA_FILE_RE,
    _SEALED_EXCLUDED_MODEL_SCRIPT_RE,
    _SPLIT_COL_NAMES,
    _confine_regular_file,
    _contains_holdout_disclosure,
    _is_allowed_preholdout_split,
    _is_confined_dir,
    _is_post_unlock_stage_name,
    _is_secret_filename,
    _iter_stage_logs,
    _mask_secrets,
    _read_json_status,
    _safe_json,
    _sanitize_json,
    _scrub_json_tree_secrets,
    _scrub_sealed_json_tree,
    _stage_name_from_log,
)
from v3._dashboard.data_extract import _extract_stream_accounting
from v3._dashboard.render import (
    build_dashboard_payload,
    discover_sweep_job_dirs,
    render_html_string,
)
from v3._dashboard.debug_extract import _resolve_holdout_seal
from v3.lib.fit_contract import (
    load_observation_provenance,
    redact_stream_metadata_for_sealed,
)

_BUNDLE_SKIP_DIRS = frozenset({
    "__pycache__", ".numba_cache", ".pytest_cache", ".mypy_cache", ".git",
    "staged", "checkpoints", "state_dir",
})
_BUNDLE_SKIP_SUFS = (".pyc", ".pyo", ".nbc", ".nbi", ".pkl", ".pickle", ".joblib", ".pt", ".pth", ".h5", ".hdf5", ".so", ".dylib")
_BUNDLE_DATA_TEXT_SUFS = frozenset({".csv", ".tsv", ".json", ".yaml", ".yml", ".md", ".txt"})


def _bundle_slug(name: str, default: str = "run") -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", str(name or "").strip()).strip("._-")
    return cleaned[:64] or default


def _scrub_json_bytes_for_bundle(
    path: Path,
    *,
    allow_holdout: bool,
    is_state_json: bool = False,
    is_verify_cal: bool = False,
    is_run_meta: bool = False,
) -> bytes | None:
    st, obj = _read_json_status(path)
    if st != "ok" or not isinstance(obj, dict):
        return None
    doc = json.loads(json.dumps(obj))
    if is_state_json:
        doc.pop("token", None)
        if isinstance(doc.get("cmd"), str):
            doc["cmd"] = _mask_secrets(doc["cmd"])
    if is_run_meta and not allow_holdout:
        if isinstance(doc.get("stages"), list):
            doc["stages"] = [
                s for s in doc["stages"]
                if isinstance(s, dict) and not _is_post_unlock_stage_name(str(s.get("stage") or ""))
            ]
        doc.pop("claim_review", None)
        doc.pop("publication", None)
        doc.pop("policy_summary", None)
        doc = _scrub_sealed_json_tree(doc, allow_meta_keys=True)
    if is_verify_cal and not allow_holdout:
        if isinstance(doc.get("hard_failures"), list):
            doc["hard_failures"] = [
                ("[withheld while holdout seal active]" if _contains_holdout_disclosure(str(x)) else _mask_secrets(str(x)))
                for x in doc["hard_failures"]
            ]
        if isinstance(doc.get("warnings"), list):
            doc["warnings"] = [
                _mask_secrets(str(x)) for x in doc["warnings"] if not _contains_holdout_disclosure(str(x))
            ]
        if isinstance(doc.get("hard_codes"), list):
            doc["hard_codes"] = [c for c in doc["hard_codes"] if not _contains_holdout_disclosure(str(c))]
        if isinstance(doc.get("metrics"), dict):
            doc["metrics"] = _scrub_sealed_json_tree(doc["metrics"], allow_meta_keys=True)
    return (json.dumps(_sanitize_json(doc), indent=2, allow_nan=False) + "\n").encode("utf-8")


def _filter_fit_csv_for_sealed_bundle(path: Path) -> bytes:
    """Copy a calibration_fit*.csv omitting non-pre-holdout rows and scrubbing secrets."""
    import io

    buf = io.StringIO()
    with path.open("r", encoding="utf-8", errors="replace", newline="") as fh:
        rd = csv.DictReader(fh)
        if not rd.fieldnames:
            return b""
        wr = csv.DictWriter(buf, fieldnames=rd.fieldnames, lineterminator="\n")
        wr.writeheader()
        for row in rd:
            sp = str(row.get("split") or "").strip()
            if not _is_allowed_preholdout_split(sp):
                continue
            cleaned = {k: (_mask_secrets(v) if isinstance(v, str) else v) for k, v in row.items() if k is not None}
            wr.writerow(cleaned)
    return buf.getvalue().encode("utf-8")


def _filter_generic_csv_for_sealed_bundle(
    path: Path,
    *,
    max_bytes: int = 25 * 1024 * 1024,
    require_split_col: bool = False,
) -> bytes:
    """Stream-filter a CSV/TSV for a sealed bundle: drop holdout/unknown split rows, holdout disclosures & scrub secrets."""
    import io

    if path.stat().st_size > max_bytes:
        return b""
    delim = "\t" if path.suffix.lower() == ".tsv" else ","
    buf = io.StringIO()
    modified = False
    with path.open("r", encoding="utf-8", errors="replace", newline="") as fh:
        rd = csv.reader(fh, delimiter=delim)
        hdr = next(rd, [])
        if not hdr:
            return b""
        full_hdr = [str(c).strip() for c in hdr]
        split_idx = next((i for i, h in enumerate(full_hdr) if h.lower() in _SPLIT_COL_NAMES), None)
        if require_split_col and split_idx is None:
            return b""
        wr = csv.writer(buf, delimiter=delim, lineterminator="\n")
        masked_hdr = [_mask_secrets(c) for c in hdr]
        if masked_hdr != hdr:
            modified = True
        wr.writerow(masked_hdr)
        for row in rd:
            if split_idx is not None:
                sp_val = str(row[split_idx]) if split_idx < len(row) else ""
                if not _is_allowed_preholdout_split(sp_val):
                    modified = True
                    continue
            if any(_contains_holdout_disclosure(str(c)) or _HOLDOUT_DATA_FILE_RE.search(str(c)) for c in row):
                modified = True
                continue
            masked_row = [_mask_secrets(c) for c in row]
            if masked_row != row:
                modified = True
            wr.writerow(masked_row)
    if not modified:
        # Preserve original exact bytes (e.g. CRLF from csv.DictWriter) so bundled source_sha256 stays valid!
        return path.read_bytes()
    return buf.getvalue().encode("utf-8")



def _scrub_sealed_sidecar_for_bundle(path: Path) -> bytes | None:
    st, obj = _read_json_status(path)
    if st != "ok" or not isinstance(obj, dict):
        return None
    doc = _scrub_sealed_json_tree(json.loads(json.dumps(obj)), allow_meta_keys=True)
    return (json.dumps(_sanitize_json(doc), indent=2, allow_nan=False) + "\n").encode("utf-8")


def _scrub_sealed_calibration_json_for_bundle(path: Path) -> bytes | None:
    st, obj = _read_json_status(path)
    if st != "ok" or not isinstance(obj, dict):
        return None
    doc = json.loads(json.dumps(obj))
    if "stream_accounting" in doc:
        doc["stream_accounting"] = _extract_stream_accounting(doc, allow_holdout=False)
    if "stream_metadata" in doc:
        doc["stream_metadata"] = redact_stream_metadata_for_sealed(doc.get("stream_metadata"), allow_holdout=False)
    if "streams" in doc and isinstance(doc.get("streams"), dict):
        doc["streams"] = redact_stream_metadata_for_sealed(doc.get("streams"), allow_holdout=False)
    doc = _scrub_sealed_json_tree(doc, allow_meta_keys=True)
    return (json.dumps(_sanitize_json(doc), indent=2, allow_nan=False) + "\n").encode("utf-8")


def _scrub_log_for_bundle(
    path: Path,
    *,
    allow_holdout: bool,
    is_decision_trace: bool = False,
    max_bytes: int = 32 * 1024 * 1024,
) -> bytes:
    """Read a `.log(.gz)` or `.jsonl(.gz)` file, redact secrets, and filter holdout/post-unlock lines when sealed."""
    out_lines: list[str] = []
    total = 0

    def _consume(fh: Any) -> None:
        nonlocal total
        for raw_ln in fh:
            if not allow_holdout:
                if _contains_holdout_disclosure(raw_ln):
                    continue
                if is_decision_trace:
                    try:
                        rec = json.loads(raw_ln)
                        if isinstance(rec, dict) and _is_post_unlock_stage_name(str(rec.get("gate") or "")):
                            continue
                    except Exception:
                        continue
            masked = _mask_secrets(raw_ln)
            total += len(masked.encode("utf-8", errors="replace"))
            if total > max_bytes:
                out_lines.append("[bundle] truncated remaining log bytes beyond cap\n")
                break
            out_lines.append(masked)

    try:
        if path.name.lower().endswith(".gz"):
            with gzip.open(path, "rt", encoding="utf-8", errors="replace") as fh:
                try:
                    _consume(fh)
                except (EOFError, OSError):
                    pass
        else:
            with path.open("rt", encoding="utf-8", errors="replace") as fh:
                _consume(fh)
    except OSError:
        return b""
    return "".join(out_lines).encode("utf-8")


def pack_run_bundle(
    out_zip: str | Path,
    *,
    app_dir: str | Path | None = None,
    log_dir: str | Path | None = None,
    title: str | None = None,
    sweep_dirs: list[str | Path] | None = None,
    sweeps_root: str | Path | None = None,
    max_runs: int = 0,
    include_media: bool = False,
    max_file_mb: float = 25.0,
) -> tuple[Path, dict[str, Any]]:
    """Export a clean, secret-scrubbed, holdout-seal-safe `.zip` run bundle readable directly by the dashboard.

    Unzipping produces `<bundle_stem>/` containing:
      - `calibration_dashboard.html` (standalone offline dashboard; double-click with zero install)
      - `bundle_manifest.json` (run inventory, seal statuses, skipped files, viewer quickstart)
      - `vm_jobs/<sweep>/<job_id>/out/{app,v3_logs}` (directly compatible with `--sweep-dir <unzipped> --serve`)
    """
    out_p = Path(out_zip)
    if out_p.suffix.lower() != ".zip":
        out_p = out_p.with_suffix(".zip")
    parent = out_p.parent
    _mac_sys = frozenset({"/tmp", "/var", "/etc"})
    if parent.is_symlink() and str(parent) not in _mac_sys:
        raise ValueError(f"Refusing to write run bundle through symlinked directory: {parent}")
    parent.mkdir(parents=True, exist_ok=True)
    if (parent.is_symlink() and str(parent) not in _mac_sys) or out_p.is_symlink():
        raise ValueError(f"Refusing to write run bundle to symlink path: {out_p}")

    # Resolve run tuples: (sweep_label, job_id_label, app_path, raw_log_path_or_None, safe_log_path_or_None, job_path_or_None)
    # Preserve raw_log_path distinctly from safe_log_path so symlinked/invalid host log_dir ALWAYS fails closed!
    run_specs: list[tuple[str, str, Path, Path | None, Path | None, Path | None]] = []
    if sweep_dirs or sweeps_root is not None:
        pairs = discover_sweep_job_dirs(sweep_dirs=sweep_dirs, sweeps_root=sweeps_root, max_runs=max_runs)
        for sname, jd in pairs:
            app_p = jd / "out" / "app"
            raw_log_p = jd / "out" / "v3_logs"
            has_raw_log = raw_log_p.exists() or raw_log_p.is_symlink()
            safe_log_p = raw_log_p if _is_confined_dir(jd, raw_log_p) else None
            run_specs.append((sname, jd.name, app_p, raw_log_p if has_raw_log else None, safe_log_p, jd))
    elif app_dir is not None:
        app_p = Path(app_dir)
        if not app_p.is_dir() or app_p.is_symlink():
            raise ValueError(f"app_dir does not exist or is a symlink: {app_p}")
        raw_log_p = Path(log_dir) if log_dir is not None else None
        safe_log_p = raw_log_p if (raw_log_p is not None and raw_log_p.is_dir() and not raw_log_p.is_symlink()) else None
        run_specs.append((_bundle_slug(title or app_p.parent.name or "local"), _bundle_slug(app_p.name), app_p, raw_log_p, safe_log_p, None))
    else:
        raise ValueError("Provide app_dir, sweep_dirs, or sweeps_root to pack_run_bundle")

    if not run_specs:
        raise ValueError("No valid runs discovered to pack")

    payload = build_dashboard_payload(
        app_dir=app_dir,
        log_dir=log_dir,
        title=title,
        sweep_dirs=sweep_dirs,
        sweeps_root=sweeps_root,
        max_runs=max_runs,
    )
    dash_html = render_html_string(payload, live_mode=False)

    root_dir = _bundle_slug(out_p.stem, default="modeling_bundle")
    max_file_bytes = max(1, int(float(max_file_mb) * 1024 * 1024))
    manifest_runs: list[dict[str, Any]] = []
    skipped_counts: dict[str, int] = defaultdict(int)
    packed_files = 0

    fd, tmp_name = tempfile.mkstemp(prefix=".ma_bundle_", suffix=".zip.tmp", dir=str(parent))
    os.close(fd)
    tmp_p = Path(tmp_name)
    try:
        with zipfile.ZipFile(tmp_p, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
            zf.writestr(f"{root_dir}/calibration_dashboard.html", dash_html.encode("utf-8"))
            packed_files += 1

            used_slots: set[tuple[str, str]] = set()
            for idx, (sname, jid, app_p, raw_log_p, log_p, jd) in enumerate(run_specs):
                if raw_log_p is not None and log_p is None:
                    # Explicitly supplied or present host log_dir is invalid/symlinked -> fail closed!
                    seal_status, currently_sealed, holdout_looks, allow_holdout = "sealed", True, 0, False
                else:
                    seal_status, currently_sealed, holdout_looks, allow_holdout = _resolve_holdout_seal(app_p, raw_log_p, None)
                sw_slug = _bundle_slug(sname, default="sweep")
                job_slug = _bundle_slug(jid, default=f"run_{idx + 1}")
                if (sw_slug, job_slug) in used_slots:
                    job_slug = f"{job_slug}_{idx + 1}"
                used_slots.add((sw_slug, job_slug))
                arc_job = f"{root_dir}/vm_jobs/{sw_slug}/{job_slug}"
                run_file_count = 0

                def _write_bytes(arc_rel: str, data: bytes) -> None:
                    nonlocal packed_files, run_file_count
                    zf.writestr(f"{arc_job}/{arc_rel}", data)
                    packed_files += 1
                    run_file_count += 1

                _TEXT_SCRUB_SUFS = (".py", ".yaml", ".yml", ".json", ".md", ".txt", ".csv", ".tsv")

                def _copy_file_checked(src: Path, arc_rel: str, *, scrub_text: bool = False) -> None:
                    nonlocal packed_files, run_file_count
                    if not src.is_file() or src.is_symlink():
                        skipped_counts["symlink_or_missing"] += 1
                        return
                    try:
                        sz = src.stat().st_size
                    except OSError:
                        skipped_counts["io_error"] += 1
                        return
                    if sz > max_file_bytes:
                        skipped_counts["oversized"] += 1
                        return
                    if scrub_text and src.suffix.lower() in _TEXT_SCRUB_SUFS:
                        try:
                            raw_txt = src.read_text(encoding="utf-8", errors="replace")
                        except OSError:
                            skipped_counts["io_error"] += 1
                            return
                        zf.writestr(f"{arc_job}/{arc_rel}", _mask_secrets(raw_txt).encode("utf-8"))
                    else:
                        zf.write(src, arcname=f"{arc_job}/{arc_rel}")
                    packed_files += 1
                    run_file_count += 1

                # 1. Job-level metadata (state.json scrubbed, cap_projection.json)
                if jd is not None and jd.is_dir() and not jd.is_symlink():
                    st_bytes = _scrub_json_bytes_for_bundle(jd / "state.json", allow_holdout=allow_holdout, is_state_json=True)
                    if st_bytes is not None:
                        _write_bytes("state.json", st_bytes)
                    cap_p = jd / "cap_projection.json"
                    if cap_p.is_file() and not cap_p.is_symlink():
                        _copy_file_checked(cap_p, "cap_projection.json", scrub_text=True)

                # 2. Top-level app_dir contracts, reports & critiques (sealed-aware)
                top_files = [
                    "decision_contract.yaml",
                    "intervention_contract.yaml",
                    "v3_verify_cal_report.json",
                    "cal_pre_policy_critique.json",
                    "v3_handoff.json",
                    "v3_run_meta.json",
                ]
                if allow_holdout:
                    top_files.extend(["v3_verify_report.json", "cross_model_critique.json"])
                for fn in top_files:
                    fp = _confine_regular_file(app_p, fn)
                    if fp is None:
                        continue
                    if fn in ("v3_verify_cal_report.json", "v3_run_meta.json") and not allow_holdout:
                        cleaned = _scrub_json_bytes_for_bundle(
                            fp,
                            allow_holdout=False,
                            is_verify_cal=(fn == "v3_verify_cal_report.json"),
                            is_run_meta=(fn == "v3_run_meta.json"),
                        )
                        if cleaned is not None:
                            _write_bytes(f"out/app/{fn}", cleaned)
                    else:
                        _copy_file_checked(fp, f"out/app/{fn}", scrub_text=True)

                # 3. out/app/output/** (reports, briefs, CSVs, PNGs, JSONs; skip binary caches & post-unlock artifacts while sealed)
                _SEALED_OUTPUT_EXACT_SKIP = frozenset({
                    "verifier_report.json",
                    "answer.json",
                    "scenarios.csv",
                    "sensitivity.json",
                    "publication_brief.md",
                    "publication_brief.docx",
                    "publication_brief.pdf",
                    "publication_brief.html",
                    "report.md",
                    "report.html",
                    "report.pdf",
                    "report.docx",
                    "governance_appendix.md",
                    "governance_appendix.html",
                    "calibration_dashboard.html",
                    "holdout_eval.json",
                    "holdout_fit.csv",
                    "model_spec.yaml",
                })
                out_dir = app_p / "output"
                if _is_confined_dir(app_p, out_dir):
                    for p in sorted(out_dir.rglob("*")):
                        if not p.is_file() or p.is_symlink():
                            continue
                        rel = p.relative_to(out_dir)
                        rel_pos = rel.as_posix()
                        if any(part in _BUNDLE_SKIP_DIRS for part in rel.parts[:-1]):
                            skipped_counts["cache_dir"] += 1
                            continue
                        if not _is_confined_dir(out_dir, p.parent):
                            skipped_counts["symlink_dir"] += 1
                            continue
                        nl = p.name.lower()
                        if _is_secret_filename(nl) or any(_is_secret_filename(pt.lower()) for pt in rel.parts[:-1]):
                            skipped_counts["secret_name"] += 1
                            continue
                        if nl.endswith(_BUNDLE_SKIP_SUFS):
                            skipped_counts["binary_cache"] += 1
                            continue
                        if not allow_holdout:
                            # Explicitly allow holdout_seal_audit.json (the seal status record itself, zero holdout data)
                            if nl != "holdout_seal_audit.json":
                                if (
                                    nl in _SEALED_OUTPUT_EXACT_SKIP
                                    or nl.startswith(("publication_brief", "policy_", "trial_replay", "rct_replay", "prospective_eval", "cea_", "scenario", "model_spec"))
                                    or _HOLDOUT_DATA_FILE_RE.search(rel_pos)
                                    or _SEALED_EXCLUDED_MODEL_SCRIPT_RE.search(rel_pos)
                                ):
                                    skipped_counts["sealed_redacted"] += 1
                                    continue
                            if nl == "claim_review.json":
                                # While sealed, never pack agent-writable output/claim_review.json (host pre_policy_claim_review.json lives in v3_logs/)
                                skipped_counts["sealed_redacted"] += 1
                                continue
                            if (nl.startswith("calibration_fit") or nl.startswith("calibration_diagnostics") or nl == "diagnostic_timeseries.csv") and nl.endswith(".csv"):
                                _write_bytes(f"out/app/output/{rel_pos}", _filter_fit_csv_for_sealed_bundle(p))
                                continue
                            if nl == "observation_provenance.json":
                                red_prov = load_observation_provenance(app_p, allow_holdout=False)
                                _write_bytes(
                                    f"out/app/output/{rel_pos}",
                                    _mask_secrets(json.dumps({"schema": 1, "sources": red_prov["sources"], "observations": list(red_prov["observations_by_id"].values())}, indent=2)).encode("utf-8"),
                                )
                                continue
                            if nl == "stream_metadata.json":
                                st_sm, obj_sm = _read_json_status(p)
                                if st_sm == "ok" and isinstance(obj_sm, dict):
                                    raw_map = obj_sm.get("streams") if isinstance(obj_sm.get("streams"), dict) else obj_sm
                                    safe_sm = redact_stream_metadata_for_sealed(raw_map, allow_holdout=False)
                                    safe_sm = _scrub_sealed_json_tree(safe_sm, allow_meta_keys=True)
                                    out_sm = {"schema": obj_sm.get("schema", 1), "streams": safe_sm} if "streams" in obj_sm else safe_sm
                                    _write_bytes(
                                        f"out/app/output/{rel_pos}",
                                        (json.dumps(_sanitize_json(out_sm), indent=2, allow_nan=False) + "\n").encode("utf-8"),
                                    )
                                continue
                            if nl.startswith("posterior_draws") and nl.endswith(".csv"):
                                _write_bytes(f"out/app/output/{rel_pos}", _filter_generic_csv_for_sealed_bundle(p, max_bytes=max_file_bytes))
                                continue
                            if nl in ("posterior_diagnostics.json", "posterior_draws_summary.json"):
                                cleaned_pd = _scrub_sealed_sidecar_for_bundle(p)
                                if cleaned_pd is not None:
                                    _write_bytes(f"out/app/output/{rel_pos}", cleaned_pd)
                                continue
                            if nl == "calibration.json":
                                cleaned_cal = _scrub_sealed_calibration_json_for_bundle(p)
                                if cleaned_cal is not None:
                                    _write_bytes(f"out/app/output/{rel_pos}", cleaned_cal)
                                continue
                        _copy_file_checked(p, f"out/app/output/{rel_pos}", scrub_text=True)

                # 4. out/app/model/**/*.py (source code only; skip binary caches, secret files & post-unlock scripts while sealed)
                model_dir = app_p / "model"
                if _is_confined_dir(app_p, model_dir):
                    for p in sorted(model_dir.rglob("*")):
                        if not p.is_file() or p.is_symlink():
                            continue
                        rel = p.relative_to(model_dir)
                        rel_pos = rel.as_posix()
                        if any(part in _BUNDLE_SKIP_DIRS for part in rel.parts[:-1]):
                            skipped_counts["cache_dir"] += 1
                            continue
                        if not _is_confined_dir(model_dir, p.parent):
                            skipped_counts["symlink_dir"] += 1
                            continue
                        nl = p.name.lower()
                        if _is_secret_filename(nl) or any(_is_secret_filename(pt.lower()) for pt in rel.parts[:-1]):
                            skipped_counts["secret_name"] += 1
                            continue
                        if not allow_holdout and (nl.startswith("model_spec") or _SEALED_EXCLUDED_MODEL_SCRIPT_RE.search(rel_pos)):
                            skipped_counts["sealed_redacted"] += 1
                            continue
                        if nl.endswith(_BUNDLE_SKIP_SUFS) or ("_cache" in rel.parts[:-1] and not nl.endswith(".py")):
                            skipped_counts["binary_cache"] += 1
                            continue
                        if nl.endswith((".py", ".yaml", ".yml", ".json", ".md", ".txt")):
                            _copy_file_checked(p, f"out/app/model/{rel_pos}", scrub_text=True)
                        else:
                            skipped_counts["non_code_model_file"] += 1

                # 5. out/app/data_collected/** (manifest + scrubbed/filtered tabular/text by default; PDFs/XMLs when include_media=True)
                data_dir = app_p / "data_collected"
                if _is_confined_dir(app_p, data_dir):
                    for p in sorted(data_dir.rglob("*")):
                        if not p.is_file() or p.is_symlink():
                            continue
                        rel = p.relative_to(data_dir)
                        rel_pos = rel.as_posix()
                        if any(part.startswith(".") or part in _BUNDLE_SKIP_DIRS for part in rel.parts[:-1]):
                            skipped_counts["cache_dir"] += 1
                            continue
                        if not _is_confined_dir(data_dir, p.parent):
                            skipped_counts["symlink_dir"] += 1
                            continue
                        nl = p.name.lower()
                        if p.name.startswith(".") or _is_secret_filename(nl) or any(_is_secret_filename(pt.lower()) for pt in rel.parts[:-1]):
                            skipped_counts["secret_name"] += 1
                            continue
                        if not allow_holdout:
                            if nl == "data_forensics.md" or _HOLDOUT_DATA_FILE_RE.search(rel_pos):
                                skipped_counts["sealed_redacted"] += 1
                                continue
                        if (not include_media) and p.suffix.lower() not in _BUNDLE_DATA_TEXT_SUFS:
                            skipped_counts["raw_media_omitted"] += 1
                            continue
                        if not allow_holdout and p.suffix.lower() in (".csv", ".tsv"):
                            # Explicitly pre-split *_train.csv still get row-level split/holdout/secret filtering
                            # (preserving LF line endings & SHA-256 for clean train CSVs); unsplit CSVs lacking a
                            # split column are omitted while sealed because they may contain holdout rows!
                            filt = _filter_generic_csv_for_sealed_bundle(
                                p,
                                max_bytes=max_file_bytes,
                                require_split_col=not nl.endswith(("_train.csv", "_train.tsv")),
                            )
                            if filt:
                                _write_bytes(f"out/app/data_collected/{rel_pos}", filt)
                            else:
                                skipped_counts["sealed_redacted"] += 1
                            continue
                        _copy_file_checked(p, f"out/app/data_collected/{rel_pos}", scrub_text=True)

                # 6. out/v3_logs/ (metadata + scrubbed decision trace & stage logs; pre-unlock only while sealed)
                if log_p is not None and log_p.is_dir() and not log_p.is_symlink():
                    meta_names = ["v3_run_meta.json", "holdout_seal_ledger.json", "pre_policy_claim_review.json"]
                    if allow_holdout:
                        meta_names.append("claim_review.json")
                    for fn in meta_names:
                        fp = _confine_regular_file(log_p, fn)
                        if fp is None:
                            continue
                        if fn == "v3_run_meta.json" and not allow_holdout:
                            cleaned = _scrub_json_bytes_for_bundle(fp, allow_holdout=False, is_run_meta=True)
                            if cleaned is not None:
                                _write_bytes(f"out/v3_logs/{fn}", cleaned)
                        else:
                            _copy_file_checked(fp, f"out/v3_logs/{fn}")
                    # Scrub decision_trace.jsonl(.gz) -> write clean decision_trace.jsonl
                    dt_cands = []
                    for pr, nm in ((1, "decision_trace.jsonl.gz"), (0, "decision_trace.jsonl")):
                        cp = log_p / nm
                        if cp.is_file() and not cp.is_symlink():
                            try:
                                dt_cands.append((cp.stat().st_mtime, pr, cp))
                            except OSError:
                                pass
                    if dt_cands:
                        dt_cands.sort(reverse=True)
                        _write_bytes(
                            "out/v3_logs/decision_trace.jsonl",
                            _scrub_log_for_bundle(dt_cands[0][2], allow_holdout=allow_holdout, is_decision_trace=True),
                        )
                    # Scrub stage logs -> write clean <stage>.log (ZIP_DEFLATED compresses cleanly without double-gzip)
                    for _mt, lp in _iter_stage_logs(log_p):
                        st_name = _stage_name_from_log(lp)
                        if not allow_holdout and _is_post_unlock_stage_name(st_name):
                            skipped_counts["sealed_redacted"] += 1
                            continue
                        _write_bytes(f"out/v3_logs/{_bundle_slug(st_name)}.log", _scrub_log_for_bundle(lp, allow_holdout=allow_holdout))

                manifest_runs.append({
                    "sweep": sw_slug,
                    "job_id": job_slug,
                    "seal_status": seal_status,
                    "currently_sealed": currently_sealed,
                    "holdout_looks": holdout_looks,
                    "files_packed": run_file_count,
                })

            manifest_doc = {
                "schema": 1,
                "packed_at": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
                "bundle_root": root_dir,
                "include_media": bool(include_media),
                "runs": manifest_runs,
                "total_files": packed_files + 1,
                "skipped_counts": dict(skipped_counts),
                "quickstart": {
                    "offline_html": f"Open {root_dir}/calibration_dashboard.html in any browser (zero install).",
                    "local_server": f"python3 -m v3.calibration_dashboard --sweep-dir ./{root_dir} --serve --open",
                },
            }
            zf.writestr(f"{root_dir}/bundle_manifest.json", (json.dumps(manifest_doc, indent=2) + "\n").encode("utf-8"))
        os.replace(str(tmp_p), str(out_p))
    finally:
        if tmp_p.exists():
            try:
                tmp_p.unlink()
            except OSError:
                pass
    return out_p, manifest_doc

