"""Layer-5 deterministic v5 -> DMB Harbor verifier output exporter.

Builds DMB-verifier-ready deliverables strictly from host-authored v5 receipts and
visible study inputs (`output/answer.json`, `output/scenarios.csv`,
`output/calibration_fit.csv`, `output/calibration.json`, `output/bibliography.json`,
`output/model_spec.yaml`, `output/sensitivity.json`, `output/report.md`,
`model/_dmb_repro/*`, and `model/reproduce.py`). Refuses symlinks on all inputs and
outputs, writes atomically with strict finite JSON (`allow_nan=False`), rejects missing,
stale, or digest-mismatched artifacts on PUBLISHED runs, and never touches any holdout
vault. Zero domain literals.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

import yaml

from v3.host_cleanroom import (
    compute_bundle_digest,
    load_ensemble_draws,
    read_text_nofollow,
    write_text_atomic,
)
from v3.lib.dmb_format import (
    DMB_SCENARIO_HEADER,
    assemble_dmb_export_bundle,
    dump_json_strict,
    enrich_holdout_receipt_private,
    load_split_repro_draws,
    normalize_scenarios_csv_text,
    read_visible_dmb_inputs,
    scenarios_sha_matches,
    stage_repro_dir_atomic,
    summarize_draws_quantiles,
)
from v3.lib.v5_audit_helpers import is_host_authored_reproduce_py, render_host_reproduce_source
from v3.schema import SchemaError

__all__ = ["export_v5_to_dmb"]


def _refuse_symlink(path: Path, label: str) -> None:
    if path.is_symlink():
        raise SchemaError(f"Refusing symlink {label}: {path}")


def _read_json_optional(path: Path, label: str, *, allow_list: bool = False) -> Any:
    _refuse_symlink(path, label)
    if not path.exists():
        return None
    if not path.is_file():
        raise SchemaError(f"Expected regular file for {label}: {path}")
    try:
        raw = json.loads(read_text_nofollow(path))
    except Exception as exc:
        raise SchemaError(f"Invalid JSON in {label} ({path}): {exc}") from exc
    if not isinstance(raw, (dict, list) if allow_list else dict):
        raise SchemaError(f"{label} has unexpected JSON type: {type(raw).__name__}")
    return raw


def _read_yaml_optional(path: Path, label: str) -> dict[str, Any] | None:
    _refuse_symlink(path, label)
    if not path.exists():
        return None
    if not path.is_file():
        raise SchemaError(f"Expected regular file for {label}: {path}")
    try:
        raw = yaml.safe_load(read_text_nofollow(path))
    except Exception as exc:
        raise SchemaError(f"Invalid YAML in {label} ({path}): {exc}") from exc
    return dict(raw) if isinstance(raw, Mapping) else None


def _ensure_scenarios_csv(
    out_dir: Path,
    *,
    published: bool,
    expected_sha: str = "",
) -> tuple[Path, dict[str, dict[str, dict[str, Any]]], bool]:
    scen_path = out_dir / "scenarios.csv"
    _refuse_symlink(scen_path, "output/scenarios.csv")
    empty_hdr = ",".join(DMB_SCENARIO_HEADER) + "\n"
    if not published:
        write_text_atomic(scen_path, empty_hdr)
        return scen_path, {}, False
    if not scen_path.exists():
        raise SchemaError(f"Missing required output/scenarios.csv for published DMB export: {scen_path}")
    if not scen_path.is_file():
        raise SchemaError(f"output/scenarios.csv is not a regular file: {scen_path}")
    raw_bytes = scen_path.read_bytes()
    if expected_sha and not scenarios_sha_matches(raw_bytes, expected_sha):
        raise SchemaError(f"output/scenarios.csv digest mismatch against expected {expected_sha}")
    norm_txt, scenarios, has_rows = normalize_scenarios_csv_text(raw_bytes.decode("utf-8"))
    if not has_rows or not scenarios:
        raise SchemaError(f"Empty or invalid output/scenarios.csv for published DMB export: {scen_path}")
    write_text_atomic(scen_path, norm_txt)
    return scen_path, scenarios, has_rows


def _read_published_brief(out_dir: Path) -> str:
    for fn in ("publication_brief_rendered.md", "publication_brief.md"):
        p = out_dir / fn
        _refuse_symlink(p, f"output/{fn}")
        if p.is_file():
            return read_text_nofollow(p)
    return ""


def _write_reproduce_py(app_dir: Path, is_deep: bool) -> Path:
    model_dir = app_dir / "model"
    _refuse_symlink(model_dir, "model directory")
    model_dir.mkdir(parents=True, exist_ok=True)
    repro_path = model_dir / "reproduce.py"
    _refuse_symlink(repro_path, "model/reproduce.py")
    if repro_path.exists() and not is_host_authored_reproduce_py(repro_path, model_dir):
        raise SchemaError("Refusing to overwrite non-canonical builder-authored model/reproduce.py")
    write_text_atomic(repro_path, render_host_reproduce_source(is_deep))
    return repro_path


def _load_supporting_receipts(
    state_dir: Path | None,
    workflow_receipt: Mapping[str, Any] | None,
    spec_config: Mapping[str, Any] | None = None,
) -> tuple[Mapping[str, Any] | None, Mapping[str, Any] | None, dict[str, Any]]:
    wf = dict(workflow_receipt) if isinstance(workflow_receipt, Mapping) else None
    s2a: Mapping[str, Any] | None = None
    spec_doc: dict[str, Any] = {}
    if state_dir is not None:
        st = Path(state_dir)
        _refuse_symlink(st, "state_dir")
        if wf is None:
            wf = _read_json_optional(st / "v5_workflow_receipt.json", "state_dir/v5_workflow_receipt.json")
        s2a = _read_json_optional(st / "stage2a_receipt.json", "state_dir/stage2a_receipt.json")
        if s1_spec := _read_yaml_optional(st / "host_spec" / "v5_spec.yaml", "state_dir/host_spec/v5_spec.yaml"):
            spec_doc.update(s1_spec)
        if exp_cfg := _read_json_optional(st / "export_spec_config.json", "state_dir/export_spec_config.json"):
            spec_doc.update(exp_cfg)
    if isinstance(spec_config, Mapping) and spec_config:
        spec_doc.update(dict(spec_config))
        if state_dir is not None:
            cfg_p = Path(state_dir) / "export_spec_config.json"
            _refuse_symlink(cfg_p, "state_dir/export_spec_config.json")
            write_text_atomic(cfg_p, dump_json_strict(dict(spec_config)))
    if s2a is None and isinstance(wf, Mapping) and isinstance(wf.get("stage2a_receipt"), Mapping):
        s2a = wf["stage2a_receipt"]
    return wf, s2a, spec_doc


def _resolve_decision_and_state(
    out_dir: Path,
    wf: Mapping[str, Any] | None,
) -> tuple[Mapping[str, Any], str]:
    disk_dec = _read_json_optional(out_dir / "host_decision.json", "output/host_decision.json")
    wf_dec = wf.get("decision") if (isinstance(wf, Mapping) and isinstance(wf.get("decision"), Mapping)) else None
    if disk_dec is None and wf_dec is None:
        raise SchemaError("Missing host-authored output/host_decision.json for DMB export")
    wf_state = str(wf.get("final_state") or "").strip() if isinstance(wf, Mapping) else ""
    disk_state = str(disk_dec.get("final_state") or "").strip() if isinstance(disk_dec, Mapping) else ""
    if wf_state and wf_state != "PUBLISHED":
        return (wf_dec if wf_dec is not None else disk_dec or {}), wf_state
    if disk_state and disk_state != "PUBLISHED":
        return (disk_dec if disk_dec is not None else wf_dec or {}), disk_state
    final_state = disk_state or wf_state or "BLOCKED"
    return (disk_dec if disk_dec is not None else wf_dec or {}), final_state


def _load_published_artifacts(
    out_dir: Path,
    wf: Mapping[str, Any] | None,
    state_dir: Path | None,
    expected_digest: str,
) -> tuple[Mapping[str, Any] | None, dict[str, Any]]:
    host_nums = _read_json_optional(out_dir / "host_numbers.json", "output/host_numbers.json") or {}
    ho_rcpt = _read_json_optional(out_dir / "host_holdout_receipt.json", "output/host_holdout_receipt.json")
    if ho_rcpt is None and isinstance(wf, Mapping) and isinstance(wf.get("holdout_receipt"), Mapping):
        ho_rcpt = dict(wf["holdout_receipt"])
    if expected_digest:
        if ho_rcpt is not None:
            ho_dig = str(ho_rcpt.get("committed_digest") or "").strip()
            if ho_dig != expected_digest:
                raise SchemaError(f"host_holdout_receipt.json committed_digest {ho_dig!r} != {expected_digest!r}")
        if host_nums:
            hn_dig = str(host_nums.get("R:meta:committed_digest") or "").strip()
            if hn_dig != expected_digest:
                raise SchemaError(f"host_numbers.json R:meta:committed_digest {hn_dig!r} != {expected_digest!r}")
    ho_rcpt = enrich_holdout_receipt_private(ho_rcpt, wf, state_dir, expected_digest, _read_json_optional)
    return ho_rcpt, host_nums


def _load_visible_context(
    app: Path,
    manifest_p: Path,
    spec_doc: Mapping[str, Any],
    s2a_rcpt: Mapping[str, Any] | None,
    *,
    published: bool,
) -> dict[str, Any]:
    vis = read_visible_dmb_inputs(app, manifest_p, read_text_nofollow, published=published)
    split_draws = load_split_repro_draws(app, manifest_p, spec_doc, s2a_rcpt, load_ensemble_draws) if published else {}
    eval_df = split_draws.get("eval")
    return {**vis, "split_draws": split_draws, "draws_summary": summarize_draws_quantiles(eval_df)}


def _write_deliverables(out_dir: Path, docs: Mapping[str, Any]) -> dict[str, str]:
    written: dict[str, str] = {}
    for key, fname, payload, is_json in (
        ("answer_json", "answer.json", docs["answer"], True),
        ("calibration_fit_csv", "calibration_fit.csv", docs["calibration_fit_csv"], False),
        ("calibration_json", "calibration.json", docs["calibration_json"], True),
        ("bibliography_json", "bibliography.json", docs["bibliography_json"], True),
        ("model_spec_yaml", "model_spec.yaml", docs["model_spec_yaml"], False),
        ("sensitivity_json", "sensitivity.json", docs["sensitivity_json"], True),
        ("report_md", "report.md", docs["report_md"], False),
    ):
        dest = out_dir / fname
        _refuse_symlink(dest, f"output/{fname}")
        write_text_atomic(dest, dump_json_strict(payload) if is_json else payload)
        written[key] = str(dest)
    return written


def _record_export_receipts(state_dir: Path | None, summary: Mapping[str, Any]) -> None:
    if state_dir is None:
        return
    st = Path(state_dir)
    rcpt_out = st / "dmb_export_receipt.json"
    _refuse_symlink(rcpt_out, "state_dir/dmb_export_receipt.json")
    write_text_atomic(rcpt_out, dump_json_strict(dict(summary)))
    wf_p = st / "v5_workflow_receipt.json"
    existing = _read_json_optional(wf_p, "state_dir/v5_workflow_receipt.json")
    if existing is not None:
        write_text_atomic(wf_p, dump_json_strict({**existing, "dmb_export": dict(summary)}))


def _stage_and_verify_digest(
    app: Path,
    docs: Mapping[str, Any],
    manifest_p: Path,
    split_draws: Mapping[str, Any],
    expected_digest: str,
    *,
    published: bool,
) -> str | None:
    repro_dir = stage_repro_dir_atomic(
        app, docs["repro_config"], manifest_p, split_draws,
        published=published, read_text_fn=read_text_nofollow, write_text_fn=write_text_atomic,
    )
    post_digest: str | None = None
    if published:
        post_digest = compute_bundle_digest(app)
        if expected_digest and post_digest != expected_digest:
            raise SchemaError(f"Post-export bundle digest {post_digest!r} != committed_digest {expected_digest!r}")
    elif manifest_p.is_file() and not manifest_p.is_symlink():
        try:
            post_digest = compute_bundle_digest(app)
        except SchemaError:
            post_digest = None
    docs["answer"]["post_export_bundle_digest"] = post_digest
    docs["repro_config"]["answer_meta"]["post_export_bundle_digest"] = post_digest
    write_text_atomic(repro_dir / "repro_config.json", dump_json_strict(docs["repro_config"]))
    return post_digest


def export_v5_to_dmb(
    app_dir: Path,
    state_dir: Path | None = None,
    *,
    workflow_receipt: Mapping[str, Any] | None = None,
    spec_config: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Deterministically export host-verified v5 artifacts into the DMB Harbor verifier contract."""
    app = Path(app_dir)
    _refuse_symlink(app, "app_dir")
    out_dir = app / "output"
    _refuse_symlink(out_dir, "output directory")
    out_dir.mkdir(parents=True, exist_ok=True)

    wf, s2a_rcpt, spec_doc = _load_supporting_receipts(state_dir, workflow_receipt, spec_config)
    host_dec, final_state = _resolve_decision_and_state(out_dir, wf)
    published = final_state == "PUBLISHED"
    expected_digest = str(host_dec.get("committed_digest") or "").strip()
    ho_rcpt, host_nums = _load_published_artifacts(out_dir, wf, state_dir, expected_digest) if published else (None, {})

    exp_scen_sha = str(ho_rcpt.get("scenarios_sha256") or "").strip() if isinstance(ho_rcpt, Mapping) else ""
    scen_path, scenarios_map, scen_existed = _ensure_scenarios_csv(out_dir, published=published, expected_sha=exp_scen_sha)
    is_deep = bool(wf["is_deep"]) if (isinstance(wf, Mapping) and wf.get("is_deep") is not None) else True
    manifest_p = out_dir / "manifest.yaml"
    vis_ctx = _load_visible_context(app, manifest_p, spec_doc, s2a_rcpt, published=published)
    repro_path = _write_reproduce_py(app, is_deep=is_deep)
    docs = assemble_dmb_export_bundle({
        **vis_ctx, "host_dec": host_dec, "final_state": final_state, "ho_rcpt": ho_rcpt,
        "s2a_rcpt": s2a_rcpt, "host_nums": host_nums, "scen_info": (scenarios_map, scen_existed),
        "spec_doc": spec_doc, "is_deep": is_deep, "post_digest": None,
        "brief_text": _read_published_brief(out_dir) if published else "",
    })
    post_digest = _stage_and_verify_digest(
        app, docs, manifest_p, vis_ctx["split_draws"], expected_digest, published=published,
    )
    written = _write_deliverables(out_dir, docs)
    summary = {
        "schema_version": 2, "final_state": docs["answer"]["final_state"], "verdict": docs["answer"]["verdict"],
        "committed_digest": docs["answer"]["committed_digest"], "post_export_bundle_digest": post_digest,
        **written, "scenarios_csv": str(scen_path), "reproduce_py": str(repro_path),
    }
    _record_export_receipts(state_dir, summary)
    return summary
