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
from typing import Mapping

import yaml

from v3.host_cea import estimand_horizon
from v3.host_cleanroom import (
    compute_bundle_digest,
    load_ensemble_draws,
    read_text_nofollow,
    write_text_atomic,
)
from v3.lib.dmb_format import (
    DMB_SCENARIO_HEADER,
    _fmt_ci,
    _fmt_report_decimal,
    _map,
    _s,
    _seq,
    _seq_maps,
    assemble_dmb_export_bundle,
    backfill_stage1_data_manifest,
    dump_json_strict,
    fin_or_none,
    int_or_none,
    load_split_repro_draws,
    normalize_scenarios_csv_text,
    read_visible_dmb_inputs,
    scenarios_sha_matches,
    stage_repro_dir_atomic,
    summarize_draws_quantiles,
)
from v3.lib.v5_audit_helpers import is_host_authored_reproduce_py, render_host_reproduce_source
from v3.schema import ManifestV2, SchemaError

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
    if not published:
        write_text_atomic(scen_path, ",".join(DMB_SCENARIO_HEADER) + "\n")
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
    _refuse_symlink(model_dir := app_dir / "model", "model directory")
    model_dir.mkdir(parents=True, exist_ok=True)
    _refuse_symlink(repro_path := model_dir / "reproduce.py", "model/reproduce.py")
    if repro_path.exists() and not is_host_authored_reproduce_py(repro_path, model_dir):
        raise SchemaError("Refusing to overwrite non-canonical builder-authored model/reproduce.py")
    write_text_atomic(repro_path, render_host_reproduce_source(is_deep))
    return repro_path


def _load_supporting_receipts(state_dir, workflow_receipt, spec_config=None):
    wf = dict(workflow_receipt) if isinstance(workflow_receipt, Mapping) else None
    s2a, spec_doc = None, {}
    if state_dir is not None:
        _refuse_symlink(st := Path(state_dir), "state_dir")
        wf = wf if wf is not None else _read_opt(st / "v5_workflow_receipt.json", "state_dir/v5_workflow_receipt.json")
        s2a = _read_opt(st / "stage2a_receipt.json", "state_dir/stage2a_receipt.json")
        for rel, is_y in (("host_spec/v5_spec.yaml", True), ("export_spec_config.json", False)):
            if cfg_d := _read_opt(st / rel, f"state_dir/{rel}", is_yaml=is_y):
                spec_doc.update(cfg_d)
    if isinstance(spec_config, Mapping) and spec_config:
        spec_doc.update(spec_config)
        if state_dir is not None:
            _write_nofollow(
                Path(state_dir) / "export_spec_config.json", "state_dir/export_spec_config.json", dump_json_strict(dict(spec_config)),
            )
    if s2a is None and isinstance(wf_s2a := _map(wf).get("stage2a_receipt"), Mapping):
        s2a = wf_s2a
    return wf, s2a, spec_doc


def _resolve_decision_and_state(out_dir, wf):
    disk_dec = _read_opt(out_dir / "host_decision.json", "output/host_decision.json")
    wf_dec = wd if isinstance(wd := _map(wf).get("decision"), Mapping) else None
    if disk_dec is None and wf_dec is None:
        raise SchemaError("Missing host-authored output/host_decision.json for DMB export")
    wf_st, d_st = _s(_map(wf), "final_state"), _s(_map(disk_dec), "final_state")
    if wf_st and wf_st != "PUBLISHED":
        return (wf_dec if wf_dec is not None else disk_dec or {}), wf_st
    if d_st and d_st != "PUBLISHED":
        return (disk_dec if disk_dec is not None else wf_dec or {}), d_st
    return (disk_dec if disk_dec is not None else wf_dec or {}), (d_st or wf_st or "BLOCKED")


def _fit_rows_of(obj):
    return list(_seq(_map(_map(obj).get("holdout_report")).get("fit_rows")))


def _enrich_ho_fit_rows(ho_rcpt, wf, ho_ledger, expected_digest):
    if not isinstance(ho_rcpt, Mapping) or _fit_rows_of(ho_rcpt):
        return dict(ho_rcpt) if isinstance(ho_rcpt, Mapping) else ho_rcpt
    dig = expected_digest or _s(ho_rcpt, "committed_digest")
    wf_ho = _map(_map(wf).get("holdout_receipt"))
    fit_rows = (_fit_rows_of(wf_ho) if (wf_ho and (not dig or _s(wf_ho, "committed_digest") == dig)) else []) or (
        _fit_rows_of(_map(_map(ho_ledger).get("facts")).get(dig)) if dig else []
    )
    return {**ho_rcpt, "holdout_report": {**_map(ho_rcpt.get("holdout_report")), "fit_rows": fit_rows}} if fit_rows else dict(ho_rcpt)


def _load_published_artifacts(out_dir, wf, ho_ledger, expected_digest):
    host_nums = _read_opt(out_dir / "host_numbers.json", "output/host_numbers.json") or {}
    ho_rcpt = _read_opt(out_dir / "host_holdout_receipt.json", "output/host_holdout_receipt.json")
    if ho_rcpt is None and isinstance(wf_ho := _map(wf).get("holdout_receipt"), Mapping):
        ho_rcpt = dict(wf_ho)
    if expected_digest:
        for name, rec, key in (
            ("host_holdout_receipt.json", ho_rcpt, "committed_digest"),
            ("host_numbers.json", host_nums or None, "R:meta:committed_digest"),
        ):
            if rec is not None and (got := _s(rec, key)) != expected_digest:
                raise SchemaError(f"{name} {key} {got!r} != {expected_digest!r}")
    return _enrich_ho_fit_rows(ho_rcpt, wf, ho_ledger, expected_digest), host_nums


def _load_visible_context(app, manifest_p, spec_doc, s2a_rcpt, *, published):
    vis = read_visible_dmb_inputs(app, manifest_p, read_text_nofollow, published=published)
    split_draws = load_split_repro_draws(app, manifest_p, spec_doc, s2a_rcpt, load_ensemble_draws) if published else {}
    return {**vis, "split_draws": split_draws, "draws_summary": summarize_draws_quantiles(split_draws.get("eval"))}


def _is_dig(val):
    return isinstance(val, str) and val.startswith("sha256:") and len(val) > 7


def build_holdout_seal_audit(holdout_ledger, ho_rcpt, host_nums, committed_digest=""):
    """Build deterministic output/holdout_seal_audit.json from holdout ledger and receipt."""
    hl, ho, hn = _map(holdout_ledger), _map(ho_rcpt), _map(host_nums)
    looks = next(
        (v for x in (hl.get("holdout_looks"), ho.get("holdout_looks"), hn.get("R:meta:holdout_looks"))
         if (v := int_or_none(x)) is not None),
        0,
    )
    reasons = [s for x in _seq(hl.get("breach_reasons")) if (s := str(x).strip())]
    raw_st, first_dig = _s(hl, "status"), (_s(hl, "first_digest") or None)
    breach = any((hl.get("breach"), looks > 1, reasons, raw_st == "breached"))
    status = (
        "breach" if breach else "unknown" if not (hl or ho)
        else "released_unscored" if (raw_st == "released" or _seq(hl.get("unscored_attempts")))
        else "committed_single_look" if (looks == 1 and raw_st in ("committed", ""))
        else "unopened" if looks == 0 else "unknown"
    )
    sealed = (not breach) and any((
        raw_st == "committed", _is_dig(first_dig), bool(_map(hl.get("facts"))), _is_dig(ho.get("vault_data_digest")),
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
    by_id, cl_id = ({_s(x, "finding_id"): x for x in _seq_maps(rl.get(k))} for k in ("findings", "closures"))
    for r in (_seq_maps(hd.get("review_findings_status")) or list(by_id.values())):
        fid = _s(r, "finding_id")
        bf, cl = by_id.get(fid, {}), cl_id.get(fid, {})
        st = _s(r, "status") or _s(cl, "resolution") or "open"
        cr, rem = _s(r, "closure_resolution") or _s(cl, "resolution"), _s(r, "remediation")
        if rem == "external_evidence" or cr == "evidence_limited" or st != "resolved":
            req = _s(bf, "requested_evidence") or _s(r, "evidence_note") or _s(cl, "evidence_note") or _s(bf, "explanation")
            _push_ne(out, seen, fid, (_s(r, "check"), _s(r, "impact"), rem, st, req, bf.get("affected_claims") or r.get("affected_claims")))


def build_next_evidence(host_dec, review_ledger=None):
    """Build structured next_evidence list from open findings, review status, and violations."""
    hd, rl, out, seen = _map(host_dec), _map(review_ledger), [], set()
    for f in _seq_maps(hd.get("open_pivotal_findings")):
        _push_ne(out, seen, _s(f, "finding_id"), (
            _s(f, "check"), _s(f, "impact"), _s(f, "remediation") or "model",
            "open", _s(f, "requested_evidence") or _s(f, "explanation"), f.get("affected_claims"),
        ))
    _ne_review_cands(hd, rl, out, seen)
    for imp, vkey in (("blocking", "blocking_violations"), ("restricting", "restricting_violations")):
        for v in _seq_maps(hd.get(vkey)):
            code, subj = _s(v, "code") or "VIOLATION", _s(v, "subject")
            _push_ne(out, seen, f"{code}:{subj}" if subj else code, (
                code, imp, "evidence_or_model_repair", "open", _s(v, "detail") or f"Resolve {code}", v.get("affected_claims"),
            ))
    return out


def _load_state_ledgers(state_dir):
    if state_dir is None:
        return None, None
    _refuse_symlink(st := Path(state_dir), "state_dir")
    return (
        _read_opt(st / "holdout_ledger.json", "state_dir/holdout_ledger.json"),
        _read_opt(st / "review_ledger.json", "state_dir/review_ledger.json"),
    )


def _write_deliverables(out_dir, docs):
    docs["report_md"] = _append_m3b_report_sections(docs["report_md"], docs["answer"], docs["sensitivity_json"])
    written = {}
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
        _write_nofollow(dest := out_dir / fname, f"output/{fname}", dump_json_strict(payload) if is_json else payload)
        written[key] = str(dest)
    return written


def _build_audit_extras(host_dec, ho_rcpt, host_nums, ho_ledger, rev_ledger, *, published):
    ho_vis, hn_vis = (ho_rcpt if published else None), (host_nums if published else {})
    dig = _s(host_dec, "committed_digest") or _s(_map(ho_vis), "committed_digest") or _s(hn_vis, "R:meta:committed_digest")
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
        _write_nofollow(st / "dmb_export_receipt.json", "state_dir/dmb_export_receipt.json", dump_json_strict(summary))
        wf_p = st / "v5_workflow_receipt.json"
        if (existing := _read_opt(wf_p, "state_dir/v5_workflow_receipt.json")) is not None:
            write_text_atomic(wf_p, dump_json_strict({**existing, "dmb_export": summary}))
    return summary


def _stage_and_verify_digest(app, docs, manifest_p, split_draws, expected_digest, *, published):
    repro_dir = stage_repro_dir_atomic(
        app, docs["repro_config"], manifest_p, split_draws,
        published=published, read_text_fn=read_text_nofollow, write_text_fn=write_text_atomic,
    )
    post_digest = None
    if published:
        post_digest = compute_bundle_digest(app)
        if expected_digest and post_digest != expected_digest:
            raise SchemaError(f"Post-export bundle digest {post_digest!r} != committed_digest {expected_digest!r}")
    elif manifest_p.is_file() and not manifest_p.is_symlink():
        try:
            post_digest = compute_bundle_digest(app)
        except SchemaError:
            pass
    docs["answer"]["post_export_bundle_digest"] = post_digest
    docs["repro_config"]["answer_meta"]["post_export_bundle_digest"] = post_digest
    write_text_atomic(repro_dir / "repro_config.json", dump_json_strict(docs["repro_config"]))
    return post_digest


def _fmt_opt(v):
    return _fmt_report_decimal(fv) if (fv := fin_or_none(v)) is not None else "—"


def _fmt_pt_ci(m, k_pt, k_lo, k_hi, dash=""):
    if m.get(k_pt) is None and not dash:
        return "—"
    return f"{_fmt_opt(m.get(k_pt))} {_fmt_ci(m.get(k_lo), m.get(k_hi), dash)}".strip()


def _md_tbl(title, hdr, sep, body):
    return "\n".join((f"## {title}", "", f"| {hdr} |", f"| {sep} |", *body)) if body else ""


def _trial_md_sec(ans_m):
    wh = str(ans_m.get("verdict") or "") in ("WITHHELD", "BLOCKED", "INVALID")
    tc = ans_m.get("trial_confrontation")
    trials = _seq_maps(tc.get("trials") if isinstance(tc, Mapping) else tc)
    return _md_tbl(
        "External Trial Confrontation",
        "Trial | Estimand | Observed (95% CI) | Modeled (95% CI) | Gap | Achievability | Status",
        "--- | --- | --- | --- | ---: | ---: | ---",
        [
            f"| `{_s(r, 'trial_id')}` | `{_s(r, 'estimand_id')}` | "
            f"{_fmt_pt_ci(r, 'observed_point', 'observed_ci_low', 'observed_ci_high')} | "
            f"{'WITHHELD' if wh else _fmt_pt_ci(r, 'modeled_point', 'modeled_ci_low', 'modeled_ci_high')} | "
            f"{'WITHHELD' if wh else _fmt_opt(r.get('standardized_gap'))} | "
            f"{'WITHHELD' if wh else _fmt_opt(r.get('post_hoc_achievability'))} | "
            f"{_s(r, 'status')}{' (sign_inverted)' if r.get('sign_inverted') else ''} |"
            for r in trials
        ],
    )


def _fa_md_sec(sensitivity_json):
    fa_m = next((a for a in _seq_maps(_map(sensitivity_json).get("analyses")) if a.get("name") == "fixed_assumption_boundary_sweep"), {})
    return _md_tbl(
        "Fixed-Assumption Sensitivity",
        "Parameter | Value [Lower, Upper] | Grounded | Frontier Flip | Sign Flip",
        "--- | --- | --- | --- | ---",
        [
            f"| `{_s(a, 'name')}` | {_fmt_pt_ci(a, 'value', 'lower', 'upper', '—')} | "
            f"{' | '.join('yes' if a.get(k) else 'no' for k in ('grounded', 'frontier_flipped', 'contrast_sign_flipped'))} |"
            for a in _seq_maps(fa_m.get("assumptions"))
        ],
    )


def _append_m3b_report_sections(report_md, answer, sensitivity_json):
    secs = [s for s in (_trial_md_sec(_map(answer)), _fa_md_sec(sensitivity_json)) if s]
    return f"{report_md.rstrip()}\n\n" + "\n\n".join(secs) + "\n" if secs else report_md


def _extend_repro_horizon(spec_doc, prop_doc, manifest_p):
    """Extend holdout_horizon in spec_doc when manifest estimands span beyond the locked holdout window."""
    if not manifest_p.is_file():
        return spec_doc
    src_m = {**_map(prop_doc), **spec_doc}
    h_orig = src_m.get("holdout_origin") if src_m.get("holdout_origin") is not None else src_m.get("origin")
    if h_orig is None:
        return spec_doc
    h_cur = int_or_none(src_m.get("holdout_horizon")) or int_or_none(src_m.get("horizon")) or 1
    ppy = fin_or_none(src_m.get("periods_per_year")) or 1.0
    est_h = estimand_horizon(ManifestV2.from_yaml_file(manifest_p), h_orig, periods_per_year=ppy)
    return {**spec_doc, "holdout_horizon": int(est_h)} if est_h > h_cur else spec_doc


def export_v5_to_dmb(app_dir, state_dir=None, *, workflow_receipt=None, spec_config=None):
    """Deterministically export host-verified v5 artifacts into the DMB Harbor verifier contract."""
    _refuse_symlink(app := Path(app_dir), "app_dir")
    _refuse_symlink(out_dir := app / "output", "output directory")
    out_dir.mkdir(parents=True, exist_ok=True)
    wf, s2a_rcpt, spec_doc = _load_supporting_receipts(state_dir, workflow_receipt, spec_config)
    ho_ledger, rev_ledger = _load_state_ledgers(state_dir)
    host_dec, final_state = _resolve_decision_and_state(out_dir, wf)
    published = final_state == "PUBLISHED"
    expected_digest = _s(host_dec, "committed_digest")
    ho_rcpt, host_nums = _load_published_artifacts(out_dir, wf, ho_ledger, expected_digest) if published else (None, {})
    scen_path, scenarios_map, scen_existed = _ensure_scenarios_csv(
        out_dir, published=published, expected_sha=_s(_map(ho_rcpt), "scenarios_sha256"),
    )
    is_deep = _map(wf).get("is_deep") is not False
    manifest_p = out_dir / "manifest.yaml"
    backfill_stage1_data_manifest(app, read_text_nofollow, write_text_atomic, published=published)
    vis_ctx = _load_visible_context(app, manifest_p, spec_doc, s2a_rcpt, published=published)
    if published:
        spec_doc = _extend_repro_horizon(spec_doc, vis_ctx.get("prop_doc"), manifest_p)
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
