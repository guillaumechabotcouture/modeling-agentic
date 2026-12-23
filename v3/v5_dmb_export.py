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
    _map,
    _s,
    _seq,
    assemble_dmb_export_bundle,
    backfill_stage1_data_manifest,
    dump_json_strict,
    enrich_holdout_receipt_private,
    int_or_none,
    load_split_repro_draws,
    normalize_scenarios_csv_text,
    read_visible_dmb_inputs,
    scenarios_sha_matches,
    stage_repro_dir_atomic,
    summarize_draws_quantiles,
)
from v3.lib.v5_audit_helpers import is_host_authored_reproduce_py, render_host_reproduce_source
from v3.schema import SchemaError

__all__ = ["build_holdout_seal_audit", "build_next_evidence", "export_v5_to_dmb"]


def _refuse_symlink(path, label):
    if path.is_symlink():
        raise SchemaError(f"Refusing symlink {label}: {path}")


def _write_nofollow(path, label, text):
    _refuse_symlink(path, label)
    write_text_atomic(path, text)


def _read_opt(path, label, *, is_yaml=False):
    _refuse_symlink(path, label)
    if not path.exists():
        return None
    if not path.is_file():
        raise SchemaError(f"Expected regular file for {label}: {path}")
    try:
        raw = (yaml.safe_load if is_yaml else json.loads)(read_text_nofollow(path))
    except Exception as exc:
        raise SchemaError(f"Invalid {'YAML' if is_yaml else 'JSON'} in {label} ({path}): {exc}") from exc
    if not isinstance(raw, Mapping):
        if is_yaml:
            return None
        raise SchemaError(f"{label} has unexpected JSON type: {type(raw).__name__}")
    return dict(raw)


def _ensure_scenarios_csv(out_dir, *, published, expected_sha=""):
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


def _read_published_brief(out_dir):
    for fn in ("publication_brief_rendered.md", "publication_brief.md"):
        p = out_dir / fn
        _refuse_symlink(p, f"output/{fn}")
        if p.is_file():
            return read_text_nofollow(p)
    return ""


def _write_reproduce_py(app_dir, is_deep):
    model_dir = app_dir / "model"
    _refuse_symlink(model_dir, "model directory")
    model_dir.mkdir(parents=True, exist_ok=True)
    repro_path = model_dir / "reproduce.py"
    _refuse_symlink(repro_path, "model/reproduce.py")
    if repro_path.exists() and not is_host_authored_reproduce_py(repro_path, model_dir):
        raise SchemaError("Refusing to overwrite non-canonical builder-authored model/reproduce.py")
    write_text_atomic(repro_path, render_host_reproduce_source(is_deep))
    return repro_path


def _load_supporting_receipts(state_dir, workflow_receipt, spec_config=None):
    wf = dict(workflow_receipt) if isinstance(workflow_receipt, Mapping) else None
    s2a: Mapping[str, Any] | None = None
    spec_doc: dict[str, Any] = {}
    if state_dir is not None:
        st = Path(state_dir)
        _refuse_symlink(st, "state_dir")
        if wf is None:
            wf = _read_opt(st / "v5_workflow_receipt.json", "state_dir/v5_workflow_receipt.json")
        s2a = _read_opt(st / "stage2a_receipt.json", "state_dir/stage2a_receipt.json")
        for rel, is_y in (("host_spec/v5_spec.yaml", True), ("export_spec_config.json", False)):
            if cfg_d := _read_opt(st / rel, f"state_dir/{rel}", is_yaml=is_y):
                spec_doc.update(cfg_d)
    if isinstance(spec_config, Mapping) and spec_config:
        spec_doc.update(dict(spec_config))
        if state_dir is not None:
            _write_nofollow(
                Path(state_dir) / "export_spec_config.json",
                "state_dir/export_spec_config.json",
                dump_json_strict(dict(spec_config)),
            )
    if s2a is None and isinstance(wf, Mapping) and isinstance(wf.get("stage2a_receipt"), Mapping):
        s2a = wf["stage2a_receipt"]
    return wf, s2a, spec_doc


def _resolve_decision_and_state(out_dir, wf):
    disk_dec = _read_opt(out_dir / "host_decision.json", "output/host_decision.json")
    wf_dec = wf.get("decision") if (isinstance(wf, Mapping) and isinstance(wf.get("decision"), Mapping)) else None
    if disk_dec is None and wf_dec is None:
        raise SchemaError("Missing host-authored output/host_decision.json for DMB export")
    wf_state = str(wf.get("final_state") or "").strip() if isinstance(wf, Mapping) else ""
    disk_state = str(disk_dec.get("final_state") or "").strip() if isinstance(disk_dec, Mapping) else ""
    if wf_state and wf_state != "PUBLISHED":
        return (wf_dec if wf_dec is not None else disk_dec or {}), wf_state
    if disk_state and disk_state != "PUBLISHED":
        return (disk_dec if disk_dec is not None else wf_dec or {}), disk_state
    return (disk_dec if disk_dec is not None else wf_dec or {}), (disk_state or wf_state or "BLOCKED")


def _load_published_artifacts(out_dir, wf, state_dir, expected_digest):
    host_nums = _read_opt(out_dir / "host_numbers.json", "output/host_numbers.json") or {}
    ho_rcpt = _read_opt(out_dir / "host_holdout_receipt.json", "output/host_holdout_receipt.json")
    if ho_rcpt is None and isinstance(wf, Mapping) and isinstance(wf.get("holdout_receipt"), Mapping):
        ho_rcpt = dict(wf["holdout_receipt"])
    if expected_digest:
        for name, rec, key in (
            ("host_holdout_receipt.json", ho_rcpt, "committed_digest"),
            ("host_numbers.json", host_nums or None, "R:meta:committed_digest"),
        ):
            if rec is not None and (got := str(rec.get(key) or "").strip()) != expected_digest:
                raise SchemaError(f"{name} {key} {got!r} != {expected_digest!r}")
    ho_rcpt = enrich_holdout_receipt_private(ho_rcpt, wf, state_dir, expected_digest, _read_opt)
    return ho_rcpt, host_nums


def _load_visible_context(app, manifest_p, spec_doc, s2a_rcpt, *, published):
    vis = read_visible_dmb_inputs(app, manifest_p, read_text_nofollow, published=published)
    split_draws = load_split_repro_draws(app, manifest_p, spec_doc, s2a_rcpt, load_ensemble_draws) if published else {}
    eval_df = split_draws.get("eval")
    return {**vis, "split_draws": split_draws, "draws_summary": summarize_draws_quantiles(eval_df)}


def _is_dig(val):
    return isinstance(val, str) and val.startswith("sha256:") and len(val) > 7


def build_holdout_seal_audit(
    holdout_ledger: Mapping[str, Any] | None,
    ho_rcpt: Mapping[str, Any] | None,
    host_nums: Mapping[str, Any] | None,
    committed_digest: str = "",
) -> dict[str, Any]:
    """Build deterministic output/holdout_seal_audit.json from holdout ledger and receipt."""
    hl, ho, hn = _map(holdout_ledger), _map(ho_rcpt), _map(host_nums)
    looks = next(filter(lambda x: x is not None, map(int_or_none, (
        hl.get("holdout_looks"), ho.get("holdout_looks"), hn.get("R:meta:holdout_looks"),
    ))), 0)
    reasons = [s for s in map(lambda x: str(x).strip(), _seq(hl.get("breach_reasons"))) if s]
    raw_st, first_dig = _s(hl, "status"), (_s(hl, "first_digest") or None)
    breach = any((hl.get("breach"), looks > 1, reasons, raw_st == "breached"))
    if breach:
        status = "breach"
    elif not (hl or ho):
        status = "unknown"
    else:
        status = (
            "released_unscored" if (raw_st == "released" or bool(_seq(hl.get("unscored_attempts"))))
            else "committed_single_look" if (looks == 1 and raw_st in ("committed", ""))
            else "unopened" if looks == 0 else "unknown"
        )
    sealed = (not breach) and any((
        raw_st == "committed", _is_dig(first_dig),
        bool(_map(hl.get("facts"))), _is_dig(ho.get("vault_data_digest")),
    ))
    return {
        "schema_version": 2, "holdout_looks": looks, "status": status, "breach": breach,
        "breach_reasons": reasons, "first_digest": first_dig,
        "committed_digest": str(committed_digest or ""), "physically_sealed_holdout": sealed,
    }


def _push_ne(out, seen, fid, rec):
    if fid and fid not in seen:
        seen.add(fid)
        chk, imp, rem, st, req, cl = rec
        out.append({
            "finding_id": fid, "check": chk, "impact": imp, "remediation": rem,
            "status": st, "requested_evidence": req, "affected_claims": [str(c) for c in _seq(cl)],
        })


def _ne_review_cands(hd, rl, out, seen):
    by_id = {_s(f, "finding_id"): f for f in _seq(rl.get("findings")) if isinstance(f, Mapping)}
    cl_id = {_s(c, "finding_id"): c for c in _seq(rl.get("closures")) if isinstance(c, Mapping)}
    rows = [r for r in _seq(hd.get("review_findings_status")) if isinstance(r, Mapping)] or list(by_id.values())
    for r in rows:
        fid = _s(r, "finding_id")
        bf, cl = by_id.get(fid, {}), cl_id.get(fid, {})
        st = _s(r, "status") or _s(cl, "resolution") or "open"
        cr, rem = _s(r, "closure_resolution") or _s(cl, "resolution"), _s(r, "remediation")
        if any((rem == "external_evidence", cr == "evidence_limited", st != "resolved")):
            req = _s(bf, "requested_evidence") or _s(r, "evidence_note") or _s(cl, "evidence_note") or _s(bf, "explanation")
            _push_ne(out, seen, fid, (
                _s(r, "check"), _s(r, "impact"), rem, st, req, bf.get("affected_claims") or r.get("affected_claims"),
            ))


def build_next_evidence(host_dec: Mapping[str, Any], review_ledger: Mapping[str, Any] | None = None) -> list[dict[str, Any]]:
    """Build structured next_evidence list from open findings, review status, and violations."""
    hd, rl = _map(host_dec), _map(review_ledger)
    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    for f in _seq(hd.get("open_pivotal_findings")):
        if isinstance(f, Mapping):
            _push_ne(out, seen, _s(f, "finding_id"), (
                _s(f, "check"), _s(f, "impact"), _s(f, "remediation") or "model",
                "open", _s(f, "requested_evidence") or _s(f, "explanation"), f.get("affected_claims"),
            ))
    _ne_review_cands(hd, rl, out, seen)
    for imp, vkey in (("blocking", "blocking_violations"), ("restricting", "restricting_violations")):
        for v in _seq(hd.get(vkey)):
            if isinstance(v, Mapping):
                code, subj = _s(v, "code") or "VIOLATION", _s(v, "subject")
                _push_ne(out, seen, f"{code}:{subj}" if subj else code, (
                    code, imp, "evidence_or_model_repair", "open",
                    _s(v, "detail") or f"Resolve {code}", v.get("affected_claims"),
                ))
    return out


def _load_state_ledgers(state_dir):
    if state_dir is None:
        return None, None
    st = Path(state_dir)
    _refuse_symlink(st, "state_dir")
    return (
        _read_opt(st / "holdout_ledger.json", "state_dir/holdout_ledger.json"),
        _read_opt(st / "review_ledger.json", "state_dir/review_ledger.json"),
    )


def _write_deliverables(out_dir, docs):
    written: dict[str, str] = {}
    for key, fname, payload, is_json in (
        ("answer_json", "answer.json", docs["answer"], True),
        ("holdout_seal_audit_json", "holdout_seal_audit.json", docs["holdout_seal_audit"], True),
        ("calibration_fit_csv", "calibration_fit.csv", docs["calibration_fit_csv"], False),
        ("calibration_json", "calibration.json", docs["calibration_json"], True),
        ("bibliography_json", "bibliography.json", docs["bibliography_json"], True),
        ("model_spec_yaml", "model_spec.yaml", docs["model_spec_yaml"], False),
        ("sensitivity_json", "sensitivity.json", docs["sensitivity_json"], True),
        ("report_md", "report.md", docs["report_md"], False),
    ):
        dest = out_dir / fname
        _write_nofollow(dest, f"output/{fname}", dump_json_strict(payload) if is_json else payload)
        written[key] = str(dest)
    return written


def _build_audit_extras(host_dec, ho_rcpt, host_nums, ho_ledger, rev_ledger, *, published):
    ho_vis = ho_rcpt if (published and isinstance(ho_rcpt, Mapping)) else None
    hn_vis = host_nums if published else {}
    dig = str(host_dec.get("committed_digest") or (ho_vis or {}).get("committed_digest") or hn_vis.get("R:meta:committed_digest") or "")
    return {
        "holdout_ledger": ho_ledger, "review_ledger": rev_ledger,
        "holdout_seal_audit": build_holdout_seal_audit(ho_ledger, ho_vis, hn_vis, dig),
        "next_evidence": build_next_evidence(host_dec, rev_ledger),
    }


def _finalize_export(state_dir, docs, written, scen_path, repro_path, post_digest):
    summary = {
        "schema_version": 2, "final_state": docs["answer"]["final_state"], "verdict": docs["answer"]["verdict"],
        "committed_digest": docs["answer"]["committed_digest"], "post_export_bundle_digest": post_digest,
        **written, "scenarios_csv": str(scen_path), "reproduce_py": str(repro_path),
    }
    if state_dir is not None:
        st = Path(state_dir)
        _write_nofollow(st / "dmb_export_receipt.json", "state_dir/dmb_export_receipt.json", dump_json_strict(dict(summary)))
        wf_p = st / "v5_workflow_receipt.json"
        if (existing := _read_opt(wf_p, "state_dir/v5_workflow_receipt.json")) is not None:
            write_text_atomic(wf_p, dump_json_strict({**existing, "dmb_export": dict(summary)}))
    return summary


def _stage_and_verify_digest(app, docs, manifest_p, split_draws, expected_digest, *, published):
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
    ho_ledger, rev_ledger = _load_state_ledgers(state_dir)
    host_dec, final_state = _resolve_decision_and_state(out_dir, wf)
    published = final_state == "PUBLISHED"
    expected_digest = str(host_dec.get("committed_digest") or "").strip()
    ho_rcpt, host_nums = _load_published_artifacts(out_dir, wf, state_dir, expected_digest) if published else (None, {})

    exp_scen_sha = str(ho_rcpt.get("scenarios_sha256") or "").strip() if isinstance(ho_rcpt, Mapping) else ""
    scen_path, scenarios_map, scen_existed = _ensure_scenarios_csv(out_dir, published=published, expected_sha=exp_scen_sha)
    is_deep = not (isinstance(wf, Mapping) and wf.get("is_deep") is False)
    manifest_p = out_dir / "manifest.yaml"
    backfill_stage1_data_manifest(app, read_text_nofollow, write_text_atomic, published=published)
    vis_ctx = _load_visible_context(app, manifest_p, spec_doc, s2a_rcpt, published=published)
    repro_path = _write_reproduce_py(app, is_deep=is_deep)
    docs = assemble_dmb_export_bundle({
        **vis_ctx, "host_dec": host_dec, "final_state": final_state, "ho_rcpt": ho_rcpt,
        "s2a_rcpt": s2a_rcpt, "host_nums": host_nums, "scen_info": (scenarios_map, scen_existed),
        "spec_doc": spec_doc, "is_deep": is_deep, "post_digest": None,
        **_build_audit_extras(host_dec, ho_rcpt, host_nums, ho_ledger, rev_ledger, published=published),
        "brief_text": _read_published_brief(out_dir) if published else "",
    })
    post_digest = _stage_and_verify_digest(
        app, docs, manifest_p, vis_ctx["split_draws"], expected_digest, published=published,
    )
    written = _write_deliverables(out_dir, docs)
    return _finalize_export(state_dir, docs, written, scen_path, repro_path, post_digest)
