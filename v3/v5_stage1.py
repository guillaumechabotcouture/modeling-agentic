"""Layer-5 Stage-1 live acquisition frontend and deterministic host holdout sealer.

Enforces a hard two-step trust boundary: an untrusted acquisition agent writes raw
empirical data into an isolated staging workspace (with CLI logs/sessions confined under
`vault_dir/_stage1_logs/`), and pure deterministic host code validates provenance,
sanitizes metadata, splits train/rolling/holdout chronologically, seals holdout rows into
the vault before atomically replacing scrubbed visible data, refuses double-sealing,
emits a verified `v5_spec.yaml`, and purges raw staging data. Zero domain literals.
"""
from __future__ import annotations

import json
import os
import re
import secrets
import shutil
import tempfile
from pathlib import Path

import pandas as pd
import yaml

from v3.host_cleanroom import read_text_nofollow, write_json_atomic, write_text_atomic
from v3.host_data import check_finite_numeric_cols, parse_period_key, period_cmp_key, period_le
from v3.host_ledger import _rm_path, hash_bytes, verify_dir_isolation
from v3.lib.dmb_format import _json_safe_period, build_stage1_data_manifest, dump_json_strict
from v3.lib.stage1_helpers import build_stage1_docs, prepare_stage1_splits
from v3.lib.v5_audit_helpers import (
    STAGE1_VISIBLE_SOURCE_KEYS,
    check_driver_no_target_cols,
    check_stage1_cli_result as _check_stage1_cli_result,
    parse_vintage_year,
    sanitize_visible_sources,
    scan_visible_for_holdout_leak,
    strip_proposal_config_for_leak_scan,
    validate_literature_evidence,
    validate_source_file_bindings,
)
from v3.schema import SchemaError, _req_mapping, _req_str_dict, no_dup_json_pairs, read_unique_yaml
from v3.v5_spec import (
    _req_float,
    _req_pos_int,
    _req_str,
    _req_str_list,
    load_v5_study_bundle,
    parse_probe_levers,
)

__all__ = [
    "STAGE1_ACQUISITION_PROMPT",
    "build_stage1_acquisition_prompt",
    "make_stage1_acquire_fn",
    "resolve_or_acquire_v5_spec",
    "run_stage1_and_seal",
    "seal_stage1_acquisition",
]

_KEY_COLS = frozenset({"period", "stratum", "scenario", "draw_id", "seed"})
_DRIVER_MODES = frozenset({"frozen_at_origin", "realized_exogenous"})
_SAFE_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")
_AUX_FILE_RE = re.compile(r"^auxiliary/[A-Za-z0-9][A-Za-z0-9_.-]{0,63}\.csv$")
_TEXT_SOURCE_KEYS = tuple(
    k for k in (*STAGE1_VISIBLE_SOURCE_KEYS, "title", "publisher", "retrieved_at", "retrieval_note")
    if k not in ("file", "vintage_year")
)
_CLI_PROVIDERS = {
    "claude": ("v3.adapters.claude_cli", "run_claude", "cfg_dir", ("max_budget_usd",)),
    "codex": ("v3.adapters.codex_cli", "run_codex", "codex_home", ("fallback_model",)),
    "openai_api": ("v3.adapters.openai_api", "run_openai_api", "cfg_dir", ("fallback_model", "max_budget_usd", "cancel_event")),
}

STAGE1_ACQUISITION_PROMPT = """Collect empirical study data into `<staging_dir>/data_collected/` only.

Write these files with verified empirical data (do not build models or split holdouts):
1. `data_collected/observations.csv`: `period` (int year or ISO `YYYY`, `YYYY-MM`,
   `YYYY-MM-DD`, `YYYY-Www`), optional `stratum`, and >=1 finite numeric target column
   (separate target columns per unit; never mix units);
   unique `(period, stratum)` keys and >=5 distinct periods.
2. `data_collected/drivers/<name>.csv` (optional): `period`, optional `stratum`, finite numeric cols
   (put model covariates here; `auxiliary/*.csv` is host-only, never shipped).
3. `data_collected/sources.json`: `{"sources": [...]}` with non-empty `url` or `citation`,
   `retrieval_note` (sealed host-side), `"file"` (`observations.csv`, `drivers/<name>.csv`,
   or `literature_evidence.csv`) binding every staged CSV, and optional 4-digit `vintage_year`.
4. `data_collected/study_proposal.yaml`: `targets`, optional `target_units` / `target_source_types`
   (`measured`|`modelled`), `scenarios` (plain string IDs), `baseline_scenario`
   (factual/historical series, not counterfactual), optional `active_scenario`, `claim_ids`,
   `policy_claim_ids`, `probe_levers` (1-2 active-scenario levers: `lever_id` or
   `[lever_id, unit_cost]`), `periods_per_year`, `discount_rate`, optional `holdout_periods`,
   `rolling_periods`, `policy_horizon` (>= `holdout_periods`), `probe_horizon`
   (>= `rolling_periods`), `driver_mode` (`frozen_at_origin` or `realized_exogenous`),
   `policy_information_cutoff`.
5. `data_collected/literature_evidence.csv` (REQUIRED, >=1 row): exact columns
   `parameter,value,low,high,unit,population,endpoint,follow_up_window,source_url_or_doi`
   covering intervention effects & comparators (with `follow_up_window`), natural history/baseline
   coverage, and decision-relevant unit costs. Extract published `low`/`high` (leave blank if
   unreported; never invent bounds) and provide a valid URL/DOI/PMID in `source_url_or_doi`.

Host code deterministically seals temporal splits and scrubs post-origin rows afterward.
"""


def build_stage1_acquisition_prompt(instruction, app_dir):
    """Build a compact domain-free Stage-1 acquisition prompt for an isolated staging workspace."""
    brief, root_str, nl = str(instruction or "").strip(), str(app_dir), "\n"
    body = STAGE1_ACQUISITION_PROMPT.replace("<staging_dir>", root_str).strip()
    return f"{f'Study brief:{nl}{brief}{nl}{nl}' if brief else ''}{body}\nTarget directory: `{root_str}/data_collected/`\n"


def _no_symlink(path, label):
    if path.is_symlink():
        raise SchemaError(f"Symlink forbidden for {label}: {path}")


def _assert_no_symlinks_tree(root, label):
    _no_symlink(root, label)
    if root.is_dir():
        for dp, dns, fns in os.walk(root, followlinks=False):
            for name in (*dns, *fns):
                _no_symlink(Path(dp) / name, label)


def _check_not_already_sealed(state, vault):
    for p in (state / "stage1_seal_receipt.json", vault / "holdout.csv"):
        if p.is_symlink() or p.exists():
            raise SchemaError(f"Stage-1 already sealed: {p} already exists (refusing to re-slice)")


def _assert_vault_isolated(vault_dir, forbidden):
    _no_symlink(vault_dir, "vault_dir")
    v_res = vault_dir.resolve()
    for label, other in forbidden:
        _no_symlink(other, label)
        o_res = other.resolve()
        if v_res.is_relative_to(o_res) or o_res.is_relative_to(v_res):
            raise SchemaError(f"vault_dir ({v_res}) must be physically outside {label} ({o_res})")


def _req_regular(path, label):
    _no_symlink(path, f"mandatory {label}")
    if not path.is_file():
        raise SchemaError(f"Mandatory {label} missing: {path}")
    return path


def _read_period_csv(path, label):
    try:
        df = pd.read_csv(path, dtype={"stratum": str})
    except Exception as exc:
        raise SchemaError(f"Failed reading {label}: {exc}") from exc
    if "period" not in df.columns:
        raise SchemaError(f"{label} missing required 'period' column")
    return df


def _write_hashed(path, text):
    write_text_atomic(path, text)
    return hash_bytes(text.encode("utf-8"))


def _reap_ok(token, grace_s=2.0):
    from v3.adapters._proc import reap_tagged_processes_detailed

    rr = reap_tagged_processes_detailed([token], grace_s=grace_s)
    return bool(rr.get("quiesced")) and bool(rr.get("inspection_ok"))


def _validate_sources(sources_path, *, valid_files=None, data_root=None, require_file_bindings=False):
    try:
        parsed = json.loads(read_text_nofollow(_req_regular(sources_path, "sources.json")), object_pairs_hook=no_dup_json_pairs)
    except SchemaError:
        raise
    except Exception as exc:
        raise SchemaError(f"Invalid sources.json: {exc}") from exc
    entries = parsed if isinstance(parsed, list) else (parsed.get("sources") if isinstance(parsed, dict) else None)
    if not isinstance(entries, list) or not entries:
        raise SchemaError("sources.json must be a non-empty list or object with non-empty 'sources' list")
    root_res = Path(data_root).resolve() if data_root is not None else None
    clean_entries, aux_files = [], []
    for idx, item in enumerate(entries):
        obj = _req_mapping(item, f"sources.json entry[{idx}]")
        clean = {k: v.strip() for k in _TEXT_SOURCE_KEYS if isinstance((v := obj.get(k)), str) and v.strip()}
        if (raw_f := obj.get("file")) is not None:
            f_val = raw_f.strip() if isinstance(raw_f, str) else raw_f
            if root_res is not None and isinstance(f_val, str) and _AUX_FILE_RE.fullmatch(f_val):
                tgt = _req_regular(Path(data_root) / f_val, f"auxiliary file {f_val!r}")
                _no_symlink(tgt.parent, "auxiliary dir")
                if not tgt.resolve().is_relative_to(root_res):
                    raise SchemaError(f"Auxiliary file outside data_root: {f_val!r}")
                aux_files.append({"file": f_val, "sha256": hash_bytes(tgt.read_bytes()), "source_index": idx})
            else:
                clean["file"] = f_val
        if (yr := parse_vintage_year(obj.get("vintage_year"), strict=True, ctx=f"sources.json entry[{idx}].vintage_year")) is not None:
            clean["vintage_year"] = yr
        if "url" not in clean and "citation" not in clean:
            raise SchemaError(f"sources.json entry[{idx}] requires non-empty 'url' or 'citation'")
        clean_entries.append(clean)
    validate_source_file_bindings(clean_entries, valid_files=valid_files, base_dir=data_root, require_bindings=require_file_bindings)
    return {"sources": clean_entries}, len(clean_entries), tuple(aux_files)


def _parse_proposal_scenarios(doc):
    base = _req_str(doc.get("baseline_scenario", "baseline"), "baseline_scenario")
    scens = _req_str_list(doc["scenarios"], "scenarios", allow_empty=False) if "scenarios" in doc else (base,)
    if base not in scens:
        raise SchemaError(f"baseline_scenario {base!r} must appear in scenarios {list(scens)}")
    if (act := doc.get("active_scenario")) is not None and (act := _req_str(act, "active_scenario")) not in scens:
        raise SchemaError(f"active_scenario must be a non-empty scenario in {list(scens)}, got {act!r}")
    return base, scens, act


def _opt_target_map(doc, key, choices=None):
    if (raw := doc.get(key)) is None:
        return None
    out = {k.strip(): v.strip() for k, v in _req_str_dict(raw, key).items()}
    if choices and (bad := [v for v in out.values() if v not in choices]):
        raise SchemaError(f"{key}: invalid values {bad}")
    return out


def _validate_proposal(prop_path):
    doc = _req_mapping(read_unique_yaml(read_text_nofollow(_req_regular(prop_path, "study_proposal.yaml"))), "study_proposal.yaml")
    baseline, scens, active = _parse_proposal_scenarios(doc)
    d_mode = doc.get("driver_mode", "frozen_at_origin")
    if not isinstance(d_mode, str) or d_mode not in _DRIVER_MODES:
        raise SchemaError(f"driver_mode must be in {sorted(_DRIVER_MODES)}, got {d_mode!r}")
    if (cutoff := _json_safe_period(rc) if (rc := doc.get("policy_information_cutoff")) is not None else None) is not None:
        parse_period_key(cutoff)
    return {
        "targets": _req_str_list(doc["targets"], "targets", allow_empty=False) if "targets" in doc else None,
        "target_units": _opt_target_map(doc, "target_units"),
        "target_source_types": _opt_target_map(doc, "target_source_types", ("measured", "modelled")),
        "scenarios": scens, "baseline_scenario": baseline, "active_scenario": active,
        **{k: _req_str_list(doc.get(k), k) for k in ("claim_ids", "policy_claim_ids")},
        **{
            k: (_req_pos_int(v, k) if (v := doc.get(k)) is not None else None)
            for k in ("holdout_periods", "rolling_periods", "policy_horizon", "probe_horizon")
        },
        "probe_levers": parse_probe_levers(doc.get("probe_levers")),
        "periods_per_year": _req_float(doc.get("periods_per_year", 1.0), "periods_per_year", 0.0, lo_strict=True),
        "discount_rate": _req_float(doc.get("discount_rate", 0.03), "discount_rate", 0.0, 1.0, hi_strict=True),
        "driver_mode": d_mode, "policy_information_cutoff": cutoff,
        "allowed_realized_drivers": (
            _req_str_list(ra, "allowed_realized_drivers", allow_empty=False)
            if (ra := doc.get("allowed_realized_drivers")) is not None else None
        ),
    }


def _validate_obs_targets(df, declared_targets):
    if not (targets := declared_targets or tuple(c for c in df.columns if c not in _KEY_COLS)):
        raise SchemaError("observations.csv must include at least one numeric target column")
    if bad := [c for c in targets if c in _KEY_COLS or c not in df.columns]:
        raise SchemaError(f"Target column {bad[0]!r} missing or reserved in observations.csv")
    if viols := check_finite_numeric_cols(df, targets, "observations.csv", nan_msg="NaN or infinite values"):
        raise SchemaError(f"Target column {viols[0].subject}: {viols[0].detail}")
    return targets


def _index_obs_periods(df, has_stratum):
    table_kind, row_cmps, period_by_cmp, seen_keys = None, [], {}, set()
    for raw_p, st_val in zip(df["period"].tolist(), df["stratum"].tolist() if has_stratum else [None] * len(df)):
        kind, ck = period_cmp_key(raw_p)
        if kind != (table_kind := table_kind or kind):
            raise SchemaError(f"observations.csv mixes period granularities {table_kind!r} and {kind!r}")
        rk = (ck, str(st_val).strip()) if has_stratum else (ck,)
        if rk in seen_keys:
            raise SchemaError(f"Duplicate observation key in observations.csv: {rk!r}")
        seen_keys.add(rk)
        row_cmps.append(ck)
        period_by_cmp.setdefault(ck, _json_safe_period(raw_p))
    if len(ordered_cmps := sorted(period_by_cmp)) < 5:
        raise SchemaError(f"observations.csv requires at least 5 distinct ordered periods, got {len(ordered_cmps)}")
    return row_cmps, ordered_cmps, period_by_cmp


def _validate_observations(obs_path, declared_targets):
    if (df := _read_period_csv(_req_regular(obs_path, "observations.csv"), "observations.csv")).empty:
        raise SchemaError("observations.csv must be non-empty")
    if has_s := ("stratum" in df.columns):
        if df["stratum"].isna().any() or (df["stratum"].astype(str).str.strip() == "").any():
            raise SchemaError("observations.csv contains missing or blank stratum values")
        df["stratum"] = df["stratum"].astype(str).str.strip()
    targets = _validate_obs_targets(df, declared_targets)
    df = df[["period", *(["stratum"] if has_s else ()), *targets]].copy()
    return df, targets, *_index_obs_periods(df, has_s)


def _scrub_driver_frame(csv_p, h_pk, allow_future):
    ddf = _read_period_csv(csv_p, f"Driver CSV {csv_p.name}")
    if "stratum" in ddf.columns and not ddf["stratum"].isna().any():
        ddf["stratum"] = ddf["stratum"].astype(str).str.strip()
    d_kind, keep = None, []
    for raw_p in ddf["period"].tolist():
        kind, key = parse_period_key(raw_p)
        if kind != (d_kind := d_kind or kind):
            raise SchemaError(f"Driver CSV {csv_p.name} mixes period granularities {d_kind!r} and {kind!r}")
        keep.append(allow_future or period_le((kind, key), h_pk, f"Driver CSV {csv_p.name}", allow_cross_calendar=True))
    return ddf.loc[keep].copy()


def _load_and_scrub_drivers(drivers_dir, h_pk, driver_mode, allowed_drv, targets=()):
    if not drivers_dir.exists():
        return {}
    if not drivers_dir.is_dir():
        raise SchemaError(f"drivers path must be a non-symlink directory: {drivers_dir}")
    _assert_no_symlinks_tree(drivers_dir, "staging drivers")
    out = {}
    for csv_p in sorted(drivers_dir.glob("*.csv")):
        if not csv_p.is_file() or not _SAFE_NAME_RE.match(csv_p.stem):
            raise SchemaError(f"Invalid driver CSV name: {csv_p}")
        allow_future = driver_mode == "realized_exogenous" and (allowed_drv is None or csv_p.stem in allowed_drv)
        scrubbed = _scrub_driver_frame(csv_p, h_pk, allow_future)
        if allow_future:
            check_driver_no_target_cols(csv_p.name, list(scrubbed.columns), targets)
        out[csv_p.stem] = scrubbed
    return out


def _write_vault_and_host_spec(state_dir, vault_dir, frames, drivers, spec_doc, host_sources=None):
    vault_dir.mkdir(parents=True, exist_ok=True)
    _no_symlink(hs := state_dir / "host_spec", "host_spec")
    _rm_path(hs)
    hs.mkdir(parents=True, exist_ok=True)
    items = [
        ("vault_holdout_csv", vault_dir / "holdout.csv", frames["holdout"].to_csv(index=False)),
        *((f"host_obs_{s}_csv", hs / f"obs_{s}.csv", frames[s].to_csv(index=False)) for s in ("train", "rolling")),
        *((f"driver_{n}_csv", hs / "drivers" / f"{n}.csv", ddf.to_csv(index=False)) for n, ddf in sorted(drivers.items())),
        *((("host_sources_json", vault_dir / "sources_host.json", dump_json_strict(host_sources)),) if host_sources is not None else ()),
        ("v5_spec_yaml", sp := hs / "v5_spec.yaml", yaml.safe_dump(dict(spec_doc), sort_keys=False)),
    ]
    return sp, {k: _write_hashed(p, txt) for k, p, txt in items}


def _build_visible_stage1_files(vis_df, drivers, docs, ev_df=None):
    csvs = [
        ("observations.csv", "app_observations_csv", vis_df.to_csv(index=False), "Visible empirical observations series"),
        *((f"drivers/{n}.csv", None, ddf.to_csv(index=False), f"Exogenous driver series ({n})") for n, ddf in sorted(drivers.items())),
        *(
            (("literature_evidence.csv", "literature_evidence_csv", ev_df.to_csv(index=False), "Structured literature evidence"),)
            if ev_df is not None else ()
        ),
    ]
    m_recs = [(fn, hash_bytes(txt.encode("utf-8")), desc) for fn, _, txt, desc in csvs]
    src_txt, man_txt = dump_json_strict(docs["sources"]), dump_json_strict(build_stage1_data_manifest(m_recs, docs["sources"], ev_df=ev_df))
    files = [
        *((fn, dk, txt) for fn, dk, txt, _ in csvs),
        ("manifest.json", "data_manifest_json", man_txt),
        ("sources.json", "sources_json", src_txt),
        ("study_proposal.yaml", "study_proposal_yaml", yaml.safe_dump(docs["sanitized_proposal"], sort_keys=False)),
    ]
    vis_texts = {
        "sources.json": src_txt,
        "manifest.json": man_txt,
        "study_proposal.yaml": strip_proposal_config_for_leak_scan(docs["sanitized_proposal"]),
    }
    return files, vis_texts


def _replace_app_data_atomic(app_dir, vis_files):
    app_dir.mkdir(parents=True, exist_ok=True)
    dst, tok = app_dir / "data_collected", secrets.token_hex(4)
    stage, bak = app_dir / f".data_collected_stage_{tok}", app_dir / f".data_collected_bak_{tok}"
    stage.mkdir(parents=True, exist_ok=True)
    try:
        digs = {dk: h for fn, dk, txt in vis_files if (h := _write_hashed(stage / fn, txt)) and dk}
        if dst.exists():
            dst.rename(bak)
        try:
            stage.rename(dst)
        except Exception:
            if bak.exists() and not dst.exists():
                bak.rename(dst)
            raise
    finally:
        for tmp in (stage, bak):
            _rm_path(tmp)
    return digs


def _check_seal_dirs(stg, app, state, vault):
    _assert_no_symlinks_tree(stg, "staging_dir")
    _assert_no_symlinks_tree(vault, "vault_dir")
    _assert_vault_isolated(vault, (("app_dir", app), ("state_dir", state), ("staging_dir", stg)))
    for p in (app / "data_collected", state / "host_spec"):
        _no_symlink(p, p.name)
    _check_not_already_sealed(state, vault)


def _assemble_stage1_docs(prop, targets, split, vault_csv, drivers, sources_doc):
    docs = build_stage1_docs(prop, targets, split, vault_csv, list(drivers), sanitize_visible_sources(sources_doc))
    docs["sanitized_proposal"].update({k: dict(prop[k]) for k in ("target_units", "target_source_types") if prop.get(k) is not None})
    return docs


def seal_stage1_acquisition(
    staging_dir, app_dir, state_dir, vault_dir, *, holdout_periods=None, rolling_periods=None, require_evidence=False,
):
    """Deterministically validate, split, seal holdout to vault, scrub visible data, and emit v5_spec.yaml."""
    stg, app, state, vault = map(Path, (staging_dir, app_dir, state_dir, vault_dir))
    _check_seal_dirs(stg, app, state, vault)
    data_root = stg / "data_collected"
    prop = _validate_proposal(data_root / "study_proposal.yaml")
    obs_df, targets, row_cmps, ord_cmps, p_map = _validate_observations(data_root / "observations.csv", prop["targets"])
    frames, split, h_cmp, meta = prepare_stage1_splits(
        obs_df, row_cmps, ord_cmps, p_map, prop, holdout_periods=holdout_periods, rolling_periods=rolling_periods,
    )
    drivers = _load_and_scrub_drivers(
        data_root / "drivers", parse_period_key(split["holdout_origin"]), prop["driver_mode"], prop["allowed_realized_drivers"], targets
    )
    ev_df = validate_literature_evidence(data_root / "literature_evidence.csv", required=require_evidence)
    valid_files = {"observations.csv", *(f"drivers/{n}.csv" for n in drivers), *(["literature_evidence.csv"] if ev_df is not None else [])}
    sources_doc, n_sources, aux_files = _validate_sources(
        data_root / "sources.json", valid_files=valid_files, data_root=data_root, require_file_bindings=require_evidence
    )
    docs = _assemble_stage1_docs(prop, targets, split, vault_csv := (vault / "holdout.csv").resolve(), drivers, sources_doc)
    vis_files, vis_texts = _build_visible_stage1_files(frames["visible"], drivers, docs, ev_df)
    scan_visible_for_holdout_leak(frames["holdout"], frames["visible"], targets, vis_texts, drivers, h_cmp, evidence_df=ev_df)
    spec_path, digests = _write_vault_and_host_spec(state, vault, frames, drivers, docs["spec"], host_sources=sources_doc)
    load_v5_study_bundle(spec_path, app_dir=app, state_dir=state)
    receipt = {
        "schema_version": 1, "spec_path": str(spec_path.resolve()), "holdout_vault_path": str(vault_csv),
        **split, **meta, "targets": list(targets), "n_sources": n_sources,
        "sha256": {**digests, **_replace_app_data_atomic(app, vis_files)},
    }
    if aux_files:
        receipt["host_only_auxiliary_files"] = list(aux_files)
    write_json_atomic(state / "stage1_seal_receipt.json", receipt)
    return spec_path


def _run_stage1_attempts(instruction, acquire_fn, dirs, require_evidence=True):
    staging_dir, app, state, vault = dirs
    base_prompt = build_stage1_acquisition_prompt(instruction, staging_dir)
    prompt = base_prompt
    for attempt in range(3):
        acquire_fn(prompt, staging_dir)
        try:
            return seal_stage1_acquisition(staging_dir, app, state, vault, require_evidence=require_evidence)
        except SchemaError as exc:
            if attempt == 2 or (vault / "holdout.csv").exists() or any(
                k in (msg := str(exc)).lower() for k in ("symlink", "already sealed", "physically outside")
            ):
                raise
            prompt = (
                f"Stage-1 validation failed on `{staging_dir}/data_collected/`: {msg}\n"
                "Fix this schema defect in place (keep valid existing CSVs) and create/audit all required files "
                "(`study_proposal.yaml`, finite numeric `observations.csv`, `literature_evidence.csv`, `sources.json`, "
                "plus `drivers/<name>.csv` if used) before finishing. For NaN/missing observations, drop unreported "
                "rows or sparse columns—never impute, interpolate, or zero-fill. Do not inspect prior attempt logs.\n\n"
                f"Original Stage-1 instructions:\n{base_prompt}"
            )


def run_stage1_and_seal(instruction, app_dir, state_dir, vault_dir, *, acquire_fn=None, prepared_intake=False):
    """Run isolated Stage-1 acquisition (or seal prepared intake), emit v5_spec.yaml, and purge raw staging."""
    dirs_t = app, state, vault = tuple(map(Path, (app_dir, state_dir, vault_dir)))
    for p in dirs_t:
        _no_symlink(p, p)
    verify_dir_isolation(app, state, vault)
    _check_not_already_sealed(state, vault)
    for d in dirs_t:
        d.mkdir(parents=True, exist_ok=True)
    if prepared_intake:
        _req_regular(dc := app / "data_collected" / "observations.csv", "prepared_intake observations.csv")
        _assert_no_symlinks_tree(dc.parent, "prepared_intake data_collected")
        with tempfile.TemporaryDirectory(dir=state, prefix=".stage1_intake_") as td:
            shutil.copytree(dc.parent, Path(td) / "data_collected", symlinks=False)
            return seal_stage1_acquisition(Path(td), app, state, vault, require_evidence=False)
    if acquire_fn is None:
        raise SchemaError("acquire_fn is required when prepared_intake=False")
    _assert_no_symlinks_tree(staging_dir := state / "stage1_staging", "stage1_staging")
    (staging_dir / "data_collected").mkdir(parents=True, exist_ok=True)
    try:
        spec_path = _run_stage1_attempts(instruction, acquire_fn, (staging_dir, app, state, vault), require_evidence=True)
        _rm_path(staging_dir)
    except SchemaError as exc:
        if any(k in str(exc).lower() for k in ("symlink", "sealed", "outside")):
            _rm_path(staging_dir)
        raise
    staging_dir.mkdir(parents=True, exist_ok=True)
    write_json_atomic(
        staging_dir / "stage1_seal_receipt.json",
        {**json.loads(raw := (state / "stage1_seal_receipt.json").read_bytes()), "receipt_sha256": hash_bytes(raw)},
    )
    return spec_path


def provider_subprocess_env(extra_env=None):
    """Attach active-v5 provider subprocess defaults (no background tasks, REPO_ROOT on PYTHONPATH)."""
    env = dict(extra_env or {})
    root = str(Path(__file__).resolve().parents[1])
    cur = env.get("PYTHONPATH", os.environ.get("PYTHONPATH", ""))
    env["PYTHONPATH"] = os.pathsep.join([root, *(p for p in str(cur or "").split(os.pathsep) if p and p != root)])
    env["CLAUDE_CODE_DISABLE_BACKGROUND_TASKS"] = "1"
    return env


def _run_stage1_provider_cli(provider, prompt, *, model, cwd, cfg_dir, log_path, opts):
    if provider not in _CLI_PROVIDERS:
        raise ValueError(f"Unsupported provider: {provider!r}")
    mod_name, fn_name, cfg_k, extra_ks = _CLI_PROVIDERS[provider]
    fn = getattr(__import__(mod_name, fromlist=[fn_name]), fn_name)
    kw = {
        cfg_k: cfg_dir, "extra_env": provider_subprocess_env(opts.get("extra_env")),
        **{k: opts.get(k) for k in ("idle_timeout_s", *extra_ks)},
        **({"timeout_s": opts["timeout_s"]} if opts.get("timeout_s") is not None else {}),
    }
    return fn(prompt, model=model, cwd=cwd, log_path=log_path, read_only=bool(opts.get("read_only")), **kw)


def make_stage1_acquire_fn(args, vault_dir, state_dir=None):
    """Build a tagged, process-reaped CLI acquisition callback storing logs strictly under vault_dir."""
    v_root, call_n = Path(vault_dir), 0

    def _acquire(prompt, staging_dir):
        nonlocal call_n
        s1_logs = v_root / "_stage1_logs"
        cfg_dir, tmp_dir = s1_logs / "cli_session", s1_logs / "tmp"
        log_path = s1_logs / (f"v5_stage1_acquire_r{call_n}.jsonl" if call_n else "v5_stage1_acquire.jsonl")
        call_n += 1
        for p in (v_root, s1_logs, cfg_dir, tmp_dir, log_path):
            _no_symlink(p, "Stage-1 vault/log path")
        tmp_dir.mkdir(parents=True, exist_ok=True)
        tok = f"v5s1_{os.getpid()}_{secrets.token_hex(6)}"
        opts = {
            "idle_timeout_s": getattr(args, "idle_timeout", 480),
            "max_budget_usd": getattr(args, "max_budget_usd", None),
            "timeout_s": getattr(args, "stage1_timeout_s", None),
            "extra_env": {**dict.fromkeys(("TMPDIR", "TEMP", "TMP"), str(tmp_dir)), "_V3_RUN_PROC_TOKEN": tok, "_V5_STAGE1_TOKEN": tok},
        }
        try:
            res = _run_stage1_provider_cli(
                str(args.builder), prompt, model=str(args.builder_model), cwd=staging_dir, cfg_dir=cfg_dir, log_path=log_path, opts=opts,
            )
        finally:
            ok_q = _reap_ok(tok)
            for rt_dir in (tmp_dir, cfg_dir):
                _rm_path(rt_dir)
        return _check_stage1_cli_result(res, staging_dir, log_path, ok_q=ok_q)

    return _acquire


def resolve_or_acquire_v5_spec(args, instruction, dirs):
    """Return explicit --v5-spec or execute Stage-1 acquisition / prepared-intake sealing."""
    spec, prep = getattr(args, "v5_spec", None), bool(getattr(args, "prepared_intake", False))
    if spec is not None and prep:
        raise SchemaError("--prepared-intake cannot be combined with --v5-spec")
    if spec is not None:
        return Path(spec)
    return run_stage1_and_seal(
        instruction, dirs[0], dirs[2], dirs[3],
        acquire_fn=None if prep else make_stage1_acquire_fn(args, dirs[3], dirs[2]),
        prepared_intake=prep,
    )
