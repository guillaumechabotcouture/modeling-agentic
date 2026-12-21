"""Layer-5 Stage-1 live acquisition frontend and deterministic host holdout sealer.

Enforces a hard two-step trust boundary: an untrusted acquisition agent writes raw
empirical data into an isolated staging workspace (with CLI logs/sessions confined under
`vault_dir/_stage1_logs/`), and pure deterministic host code validates provenance,
sanitizes metadata, splits train/rolling/holdout chronologically, seals holdout rows into
the vault before atomically replacing scrubbed visible data, refuses double-sealing,
emits a verified `v5_spec.yaml`, and purges raw staging data. Zero domain literals.
"""
from __future__ import annotations

import datetime as dt
import json
import math
import os
import re
import secrets
import shutil
import tempfile
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import pandas as pd
import yaml

from v3.host_cleanroom import read_text_nofollow, write_json_atomic, write_text_atomic
from v3.host_data import parse_period_key
from v3.host_ledger import hash_bytes, verify_dir_isolation
from v3.schema import SchemaError
from v3.v5_spec import (
    _no_dup_pairs,
    _req_pos_int,
    _req_str_list,
    load_v5_study_bundle,
    parse_probe_levers,
    read_unique_yaml,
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
_ALLOWED_SOURCE_KEYS = ("url", "citation", "title", "publisher", "retrieved_at", "retrieval_note", "sha256")

STAGE1_ACQUISITION_PROMPT = """Collect empirical study data into `<staging_dir>/data_collected/` only.

Write these files with verified empirical observations (do not build models or split holdouts):
1. `data_collected/observations.csv`: columns `period` (integer year or strict ISO
   `YYYY`, `YYYY-MM`, `YYYY-MM-DD`, `YYYY-Www`), optional `stratum`, and >=1 finite
   numeric target column. Rows must have unique `(period, stratum)` keys and at least
   5 distinct ordered periods.
2. `data_collected/drivers/<name>.csv` (optional): exogenous driver series with `period`,
   optional `stratum`, and finite numeric columns.
3. `data_collected/sources.json`: JSON object `{"sources": [...]}` (or array) with
   non-empty entries, each containing non-empty `url` or `citation` and `retrieval_note`.
4. `data_collected/study_proposal.yaml`: YAML mapping declaring `targets`, `scenarios`,
   `baseline_scenario`, optional `active_scenario`, `claim_ids`, `policy_claim_ids`,
   `probe_levers`, `periods_per_year`, `discount_rate`, optional `holdout_periods`,
   `rolling_periods`, `driver_mode`, and `policy_information_cutoff`.

Host code deterministically seals temporal splits and scrubs post-origin rows afterward.
"""


def build_stage1_acquisition_prompt(instruction: str, app_dir: Path) -> str:
    """Build a compact domain-free Stage-1 acquisition prompt for an isolated staging workspace."""
    brief = str(instruction or "").strip()
    root_str = str(Path(app_dir))
    body = STAGE1_ACQUISITION_PROMPT.replace("<staging_dir>", root_str).strip()
    return f"{f'Study brief:{chr(10)}{brief}{chr(10)}{chr(10)}' if brief else ''}{body}\nTarget directory: `{root_str}/data_collected/`\n"


def _assert_no_symlinks_tree(root: Path, label: str) -> None:
    if root.is_symlink():
        raise SchemaError(f"{label} must not be a symlink: {root}")
    if not root.exists() or not root.is_dir():
        return
    stack = [root]
    while stack:
        with os.scandir(stack.pop()) as it:
            for ent in it:
                ent_p = Path(ent.path)
                if ent.is_symlink():
                    raise SchemaError(f"Symlink forbidden under {label}: {ent_p}")
                if ent.is_dir(follow_symlinks=False):
                    stack.append(ent_p)


def _safe_rmtree_nofollow(path: Path) -> None:
    if path.is_symlink() or not path.is_dir():
        if path.is_symlink() or path.exists():
            path.unlink()
        return
    with os.scandir(path) as it:
        for ent in list(it):
            _safe_rmtree_nofollow(Path(ent.path))
    path.rmdir()


def _clear_dir_contents_nofollow(root: Path) -> None:
    if root.is_symlink():
        raise SchemaError(f"Refusing symlink directory: {root}")
    if root.exists():
        with os.scandir(root) as it:
            for ent in list(it):
                _safe_rmtree_nofollow(Path(ent.path))


def _check_not_already_sealed(state: Path, vault: Path) -> None:
    for p in (state / "stage1_seal_receipt.json", vault / "holdout.csv"):
        if p.is_symlink() or p.exists():
            raise SchemaError(f"Stage-1 already sealed: {p} already exists (refusing to re-slice)")


def _assert_vault_isolated(vault_dir: Path, forbidden: Sequence[tuple[str, Path]]) -> None:
    if vault_dir.is_symlink():
        raise SchemaError(f"vault_dir must not be a symlink: {vault_dir}")
    v_res = vault_dir.resolve()
    for label, other in forbidden:
        if other.is_symlink():
            raise SchemaError(f"{label} must not be a symlink: {other}")
        o_res = other.resolve()
        if v_res == o_res or v_res in o_res.parents or o_res in v_res.parents:
            raise SchemaError(f"vault_dir ({v_res}) must be physically outside {label} ({o_res})")


def _cmp_key(kind: str, key: Any) -> Any:
    return key[1] if kind.startswith("iso:") else key


def _native_period(val: Any) -> Any:
    if isinstance(val, (dt.datetime, dt.date)):
        return val.isoformat()
    return int(val) if isinstance(val, np.integer) else (float(val) if isinstance(val, np.floating) else val)


def _req_str_seq(raw: Any, label: str, *, allow_empty: bool = True) -> tuple[str, ...]:
    out = _req_str_list(raw, label)
    if not allow_empty and not out:
        raise SchemaError(f"{label} must be a non-empty list of strings")
    return out


def _opt_pos_int(raw: Any, label: str) -> int | None:
    return None if raw is None else _req_pos_int(raw, label)


def _req_float_bound(raw: Any, label: str, lo: float, hi: float | None = None) -> float:
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise SchemaError(f"{label} must be a finite number, got {raw!r}")
    fv = float(raw)
    if not math.isfinite(fv) or (fv < lo if hi is not None else fv <= lo) or (hi is not None and fv >= hi):
        raise SchemaError(f"{label} out of valid range, got {raw!r}")
    return fv


def _req_regular(path: Path, label: str) -> Path:
    if path.is_symlink() or not path.is_file():
        raise SchemaError(f"Mandatory {label} missing or symlinked: {path}")
    return path


def _validate_sources(sources_path: Path) -> tuple[dict[str, list[dict[str, str]]], int]:
    _req_regular(sources_path, "sources.json")
    try:
        parsed = json.loads(read_text_nofollow(sources_path), object_pairs_hook=_no_dup_pairs)
    except SchemaError:
        raise
    except Exception as exc:
        raise SchemaError(f"Invalid sources.json: {exc}") from exc
    entries = parsed if isinstance(parsed, list) else (parsed.get("sources") if isinstance(parsed, dict) else None)
    if not isinstance(entries, list) or not entries:
        raise SchemaError("sources.json must be a non-empty list or object with non-empty 'sources' list")
    clean_entries: list[dict[str, str]] = []
    for idx, item in enumerate(entries):
        if not isinstance(item, Mapping):
            raise SchemaError(f"sources.json entry[{idx}] must be a JSON object")
        clean = {k: v.strip() for k in _ALLOWED_SOURCE_KEYS if isinstance((v := item.get(k)), str) and v.strip()}
        if not ("url" in clean or "citation" in clean):
            raise SchemaError(f"sources.json entry[{idx}] requires non-empty 'url' or 'citation'")
        clean_entries.append(clean)
    return {"sources": clean_entries}, len(clean_entries)


def _parse_proposal_scenarios(doc: Mapping[str, Any]) -> tuple[str, tuple[str, ...], str | None]:
    raw_base = doc.get("baseline_scenario", "baseline")
    if not isinstance(raw_base, str) or not raw_base.strip():
        raise SchemaError(f"baseline_scenario must be a non-empty string, got {raw_base!r}")
    baseline = raw_base.strip()
    scens = _req_str_seq(doc.get("scenarios"), "scenarios", allow_empty=False) if "scenarios" in doc else (baseline,)
    if baseline not in scens:
        raise SchemaError(f"baseline_scenario {baseline!r} must appear in scenarios {list(scens)}")
    act_raw = doc.get("active_scenario")
    if act_raw is None:
        return baseline, scens, None
    if not isinstance(act_raw, str) or not act_raw.strip() or act_raw.strip() not in scens:
        raise SchemaError(f"active_scenario must be a non-empty scenario in {list(scens)}, got {act_raw!r}")
    return baseline, scens, act_raw.strip()


def _validate_proposal(prop_path: Path) -> dict[str, Any]:
    doc = read_unique_yaml(read_text_nofollow(_req_regular(prop_path, "study_proposal.yaml")))
    if not isinstance(doc, Mapping):
        raise SchemaError(f"study_proposal.yaml must parse to a mapping, got {type(doc).__name__}")
    baseline, scens, active = _parse_proposal_scenarios(doc)
    d_mode = doc.get("driver_mode", "frozen_at_origin")
    if not isinstance(d_mode, str) or d_mode not in _DRIVER_MODES:
        raise SchemaError(f"driver_mode must be in {sorted(_DRIVER_MODES)}, got {d_mode!r}")
    raw_allowed, raw_cut = doc.get("allowed_realized_drivers"), doc.get("policy_information_cutoff")
    cutoff = _native_period(raw_cut) if raw_cut is not None else None
    if cutoff is not None:
        parse_period_key(cutoff)
    return {
        "targets": _req_str_seq(doc.get("targets"), "targets", allow_empty=False) if "targets" in doc else None,
        "scenarios": scens, "baseline_scenario": baseline, "active_scenario": active,
        "claim_ids": _req_str_seq(doc.get("claim_ids"), "claim_ids"),
        "policy_claim_ids": _req_str_seq(doc.get("policy_claim_ids"), "policy_claim_ids"),
        "probe_levers": parse_probe_levers(doc.get("probe_levers")),
        "periods_per_year": _req_float_bound(doc.get("periods_per_year", 1.0), "periods_per_year", 0.0),
        "discount_rate": _req_float_bound(doc.get("discount_rate", 0.03), "discount_rate", 0.0, 1.0),
        "holdout_periods": _opt_pos_int(doc.get("holdout_periods"), "holdout_periods"),
        "rolling_periods": _opt_pos_int(doc.get("rolling_periods"), "rolling_periods"),
        "driver_mode": d_mode, "policy_information_cutoff": cutoff,
        "allowed_realized_drivers": (
            _req_str_seq(raw_allowed, "allowed_realized_drivers", allow_empty=False) if raw_allowed is not None else None
        ),
    }


def _validate_obs_targets(df: pd.DataFrame, declared_targets: tuple[str, ...] | None) -> tuple[str, ...]:
    targets = declared_targets or tuple(c for c in df.columns if c not in _KEY_COLS)
    if not targets:
        raise SchemaError("observations.csv must include at least one numeric target column")
    for col in targets:
        if col in _KEY_COLS or col not in df.columns:
            raise SchemaError(f"Target column {col!r} missing or reserved in observations.csv")
        if pd.api.types.is_bool_dtype(df[col]) or not pd.api.types.is_numeric_dtype(df[col]):
            raise SchemaError(f"Target column {col!r} must be numeric (non-bool)")
        if not np.isfinite(df[col].to_numpy(dtype=float)).all():
            raise SchemaError(f"Target column {col!r} contains NaN or infinite values")
    return targets


def _index_obs_periods(df: pd.DataFrame, has_stratum: bool):
    table_kind: str | None = None
    row_cmps: list[Any] = []
    period_by_cmp: dict[Any, Any] = {}
    seen_keys: set[tuple[Any, ...]] = set()
    strata = df["stratum"].tolist() if has_stratum else [None] * len(df)
    for raw_p, st_val in zip(df["period"].tolist(), strata):
        kind, key = parse_period_key(raw_p)
        table_kind = table_kind or kind
        if kind != table_kind:
            raise SchemaError(f"observations.csv mixes period granularities {table_kind!r} and {kind!r}")
        ck = _cmp_key(kind, key)
        rk = (ck, str(st_val).strip()) if has_stratum else (ck,)
        if rk in seen_keys:
            raise SchemaError(f"Duplicate observation key in observations.csv: {rk!r}")
        seen_keys.add(rk)
        row_cmps.append(ck)
        period_by_cmp.setdefault(ck, _native_period(raw_p))
    ordered_cmps = sorted(period_by_cmp)
    if len(ordered_cmps) < 5:
        raise SchemaError(f"observations.csv requires at least 5 distinct ordered periods, got {len(ordered_cmps)}")
    return str(table_kind), row_cmps, ordered_cmps, period_by_cmp


def _validate_observations(obs_path: Path, declared_targets: tuple[str, ...] | None):
    _req_regular(obs_path, "observations.csv")
    try:
        df = pd.read_csv(obs_path)
    except Exception as exc:
        raise SchemaError(f"Failed reading observations.csv: {exc}") from exc
    if df.empty or "period" not in df.columns:
        raise SchemaError("observations.csv must be non-empty and contain a 'period' column")
    has_s = "stratum" in df.columns
    if has_s and (df["stratum"].isna().any() or any(not str(x).strip() for x in df["stratum"].tolist())):
        raise SchemaError("observations.csv contains missing or blank stratum values")
    return df, _validate_obs_targets(df, declared_targets), *_index_obs_periods(df, has_s)


def _compute_split_counts(n_total: int, hold_opt: int | None, roll_opt: int | None) -> tuple[int, int]:
    h_opt, r_opt = _opt_pos_int(hold_opt, "holdout_periods"), _opt_pos_int(roll_opt, "rolling_periods")
    n_hold = h_opt if h_opt is not None else max(1, min(math.ceil(0.2 * n_total), n_total - 4))
    if not (1 <= n_hold <= n_total - 4):
        raise SchemaError(f"holdout_periods={n_hold} out of valid range [1, {n_total - 4}] for N={n_total}")
    rem = n_total - n_hold
    n_roll = r_opt if r_opt is not None else max(1, min(math.ceil(0.2 * rem), rem - 3))
    if not (1 <= n_roll <= rem - 3):
        raise SchemaError(f"rolling_periods={n_roll} out of valid range [1, {rem - 3}] for N-n_hold={rem}")
    return n_hold, n_roll


def _scrub_driver_frame(csv_p: Path, h_kind: str, h_cmp: Any, allow_future: bool) -> pd.DataFrame:
    try:
        ddf = pd.read_csv(csv_p)
    except Exception as exc:
        raise SchemaError(f"Failed reading driver CSV {csv_p.name}: {exc}") from exc
    if "period" not in ddf.columns:
        raise SchemaError(f"Driver CSV {csv_p.name} missing required 'period' column")
    d_kind: str | None = None
    keep: list[bool] = []
    for raw_p in ddf["period"].tolist():
        kind, key = parse_period_key(raw_p)
        d_kind = d_kind or kind
        if kind != d_kind:
            raise SchemaError(f"Driver CSV {csv_p.name} mixes period granularities {d_kind!r} and {kind!r}")
        if not (h_kind.startswith("iso:") and kind.startswith("iso:")) and kind != h_kind:
            raise SchemaError(f"Driver CSV {csv_p.name} period kind {kind!r} != observations kind {h_kind!r}")
        keep.append(True if allow_future else (_cmp_key(kind, key) <= h_cmp))
    return ddf.loc[keep].copy()


def _load_and_scrub_drivers(drivers_dir: Path, h_kind: str, h_cmp: Any, driver_mode: str, allowed_drv) -> dict[str, pd.DataFrame]:
    if not drivers_dir.exists():
        return {}
    if drivers_dir.is_symlink() or not drivers_dir.is_dir():
        raise SchemaError(f"drivers path must be a non-symlink directory: {drivers_dir}")
    _assert_no_symlinks_tree(drivers_dir, "staging drivers")
    allowed_set = set(allowed_drv) if allowed_drv is not None else None
    out: dict[str, pd.DataFrame] = {}
    for csv_p in sorted(drivers_dir.glob("*.csv")):
        if csv_p.is_symlink() or not csv_p.is_file() or not _SAFE_NAME_RE.match(csv_p.stem):
            raise SchemaError(f"Invalid or symlinked driver CSV: {csv_p}")
        allow_future = driver_mode == "realized_exogenous" and (allowed_set is None or csv_p.stem in allowed_set)
        out[csv_p.stem] = _scrub_driver_frame(csv_p, h_kind, h_cmp, allow_future)
    return out


def _build_docs(prop, targets, split, vault_csv, driver_names, sources_doc) -> dict[str, Any]:
    opt = {
        k: (list(v) if k == "allowed_realized_drivers" else v)
        for k in ("active_scenario", "allowed_realized_drivers", "policy_information_cutoff")
        if (v := prop[k]) is not None
    }
    if prop["probe_levers"]:
        opt["probe_levers"] = [([lid, uc] if uc is not None else lid) for lid, uc in prop["probe_levers"]]
    common: dict[str, Any] = {
        "origin": split["origin"], "horizon": int(split["horizon"]), "holdout_origin": split["holdout_origin"],
        "scenarios": list(prop["scenarios"]), "baseline_scenario": prop["baseline_scenario"],
        "claim_ids": list(prop["claim_ids"]), "policy_claim_ids": list(prop["policy_claim_ids"]),
        "discount_rate": float(prop["discount_rate"]), "periods_per_year": float(prop["periods_per_year"]),
        "driver_mode": prop["driver_mode"], **opt,
    }
    spec: dict[str, Any] = {
        "obs_train_csv": "obs_train.csv", "obs_rolling_csv": "obs_rolling.csv", "obs_holdout_csv": str(vault_csv),
        "holdout_horizon": int(split["holdout_horizon"]), "scored_targets": list(targets), **common,
    }
    if driver_names:
        spec["driver_csvs"] = {name: f"drivers/{name}.csv" for name in sorted(driver_names)}
    return {"sources": sources_doc, "sanitized_proposal": {"targets": list(targets), **common}, "spec": spec}


def _partition_obs_frames(obs_df: pd.DataFrame, row_cmps, ordered_cmps, n_train: int, n_roll: int) -> dict[str, pd.DataFrame]:
    t_s = set(ordered_cmps[:n_train])
    r_s = set(ordered_cmps[n_train : n_train + n_roll])
    sets = {"train": t_s, "rolling": r_s, "holdout": set(ordered_cmps[n_train + n_roll :]), "visible": t_s | r_s}
    has_s = "stratum" in obs_df.columns
    idx = sorted(range(len(obs_df)), key=lambda i: (row_cmps[i], str(obs_df["stratum"].iloc[i]) if has_s else ""))
    odf = obs_df.iloc[idx].reset_index(drop=True)
    oc = [row_cmps[i] for i in idx]
    return {k: odf.loc[[c in s for c in oc]].copy() for k, s in sets.items()}


def _write_csv_hashed(path: Path, df: pd.DataFrame) -> str:
    txt = df.to_csv(index=False)
    write_text_atomic(path, txt)
    return hash_bytes(txt.encode("utf-8"))


def _write_vault_and_host_spec(state_dir: Path, vault_dir: Path, frames, drivers, spec_doc) -> tuple[Path, dict[str, str]]:
    vault_dir.mkdir(parents=True, exist_ok=True)
    host_spec_dir = state_dir / "host_spec"
    _clear_dir_contents_nofollow(host_spec_dir)
    host_spec_dir.mkdir(parents=True, exist_ok=True)
    targets = (
        ("vault_holdout_csv", vault_dir / "holdout.csv", frames["holdout"]),
        ("host_obs_train_csv", host_spec_dir / "obs_train.csv", frames["train"]),
        ("host_obs_rolling_csv", host_spec_dir / "obs_rolling.csv", frames["rolling"]),
    )
    digests = {key: _write_csv_hashed(path, df) for key, path, df in targets}
    for name, ddf in sorted(drivers.items()):
        digests[f"driver_{name}_csv"] = _write_csv_hashed(host_spec_dir / "drivers" / f"{name}.csv", ddf)
    spec_path = host_spec_dir / "v5_spec.yaml"
    spec_txt = yaml.safe_dump(dict(spec_doc), sort_keys=False)
    write_text_atomic(spec_path, spec_txt)
    digests["v5_spec_yaml"] = hash_bytes(spec_txt.encode("utf-8"))
    return spec_path, digests


def _replace_app_data_atomic(app_dir: Path, vis_df: pd.DataFrame, drivers, docs) -> dict[str, str]:
    app_dir.mkdir(parents=True, exist_ok=True)
    dst, tok = app_dir / "data_collected", secrets.token_hex(4)
    stage, bak = app_dir / f".data_collected_stage_{tok}", app_dir / f".data_collected_bak_{tok}"
    stage.mkdir(parents=True, exist_ok=True)
    try:
        digests = {"app_observations_csv": _write_csv_hashed(stage / "observations.csv", vis_df)}
        for name, ddf in sorted(drivers.items()):
            _write_csv_hashed(stage / "drivers" / f"{name}.csv", ddf)
        texts = (
            ("sources_json", "sources.json", json.dumps(docs["sources"], indent=2, sort_keys=True) + "\n"),
            ("study_proposal_yaml", "study_proposal.yaml", yaml.safe_dump(docs["sanitized_proposal"], sort_keys=False)),
        )
        for key, fname, txt in texts:
            write_text_atomic(stage / fname, txt)
            digests[key] = hash_bytes(txt.encode("utf-8"))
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
            if tmp.exists():
                _safe_rmtree_nofollow(tmp)
    return digests


def _check_seal_dirs(stg: Path, app: Path, state: Path, vault: Path) -> None:
    _assert_no_symlinks_tree(stg, "staging_dir")
    _assert_no_symlinks_tree(vault, "vault_dir")
    _assert_vault_isolated(vault, (("app_dir", app), ("state_dir", state), ("staging_dir", stg)))
    if (app / "data_collected").is_symlink() or (state / "host_spec").is_symlink():
        raise SchemaError("data_collected and host_spec paths must not be symlinks")
    _check_not_already_sealed(state, vault)


def seal_stage1_acquisition(
    staging_dir: Path,
    app_dir: Path,
    state_dir: Path,
    vault_dir: Path,
    *,
    holdout_periods: int | None = None,
    rolling_periods: int | None = None,
) -> Path:
    """Deterministically validate, split, seal holdout to vault, scrub visible data, and emit v5_spec.yaml."""
    stg, app, state, vault = Path(staging_dir), Path(app_dir), Path(state_dir), Path(vault_dir)
    _check_seal_dirs(stg, app, state, vault)
    data_root = stg / "data_collected"
    sources_doc, n_sources = _validate_sources(data_root / "sources.json")
    prop = _validate_proposal(data_root / "study_proposal.yaml")
    obs_df, targets, p_kind, row_cmps, ord_cmps, p_map = _validate_observations(data_root / "observations.csv", prop["targets"])
    n_hold, n_roll = _compute_split_counts(
        len(ord_cmps),
        holdout_periods if holdout_periods is not None else prop["holdout_periods"],
        rolling_periods if rolling_periods is not None else prop["rolling_periods"],
    )
    n_train = len(ord_cmps) - n_hold - n_roll
    frames = _partition_obs_frames(obs_df, row_cmps, ord_cmps, n_train, n_roll)
    h_cmp = ord_cmps[n_train + n_roll - 1]
    split = {"origin": p_map[ord_cmps[n_train - 1]], "horizon": n_roll, "holdout_origin": p_map[h_cmp], "holdout_horizon": n_hold}
    drivers = _load_and_scrub_drivers(data_root / "drivers", p_kind, h_cmp, prop["driver_mode"], prop["allowed_realized_drivers"])
    vault_csv = (vault / "holdout.csv").resolve()
    docs = _build_docs(prop, targets, split, vault_csv, list(drivers), sources_doc)
    spec_path, digests = _write_vault_and_host_spec(state, vault, frames, drivers, docs["spec"])
    load_v5_study_bundle(spec_path, app_dir=app, state_dir=state)
    digests.update(_replace_app_data_atomic(app, frames["visible"], drivers, docs))
    write_json_atomic(
        state / "stage1_seal_receipt.json",
        {
            "schema_version": 1, "spec_path": str(spec_path.resolve()), "holdout_vault_path": str(vault_csv),
            **split, "n_total_periods": len(ord_cmps), "n_train_periods": n_train, "n_rolling_periods": n_roll,
            "n_holdout_periods": n_hold, "targets": list(targets), "driver_mode": prop["driver_mode"],
            "n_sources": n_sources, "sha256": digests,
        },
    )
    return spec_path


def _write_staging_audit(staging_dir: Path, state_dir: Path) -> None:
    raw = (state_dir / "stage1_seal_receipt.json").read_bytes()
    write_json_atomic(staging_dir / "stage1_seal_receipt.json", {**json.loads(raw.decode("utf-8")), "receipt_sha256": hash_bytes(raw)})


def run_stage1_and_seal(
    instruction: str,
    app_dir: Path,
    state_dir: Path,
    vault_dir: Path,
    *,
    acquire_fn: Callable[[str, Path], Mapping[str, Any]] | None = None,
    prepared_intake: bool = False,
) -> Path:
    """Run isolated Stage-1 acquisition (or seal prepared intake), emit v5_spec.yaml, and purge raw staging."""
    app, state, vault = Path(app_dir), Path(state_dir), Path(vault_dir)
    if any(p.is_symlink() for p in (app, state, vault)):
        raise SchemaError("app_dir, state_dir, and vault_dir must not be symlinks")
    verify_dir_isolation(app, state, vault)
    _check_not_already_sealed(state, vault)
    for d in (app, state, vault):
        d.mkdir(parents=True, exist_ok=True)
    if prepared_intake:
        _req_regular(app / "data_collected" / "observations.csv", "prepared_intake observations.csv")
        _assert_no_symlinks_tree(app / "data_collected", "prepared_intake data_collected")
        with tempfile.TemporaryDirectory(dir=str(state), prefix=".stage1_intake_") as td:
            shutil.copytree(app / "data_collected", Path(td) / "data_collected", symlinks=False)
            return seal_stage1_acquisition(Path(td), app, state, vault)
    if acquire_fn is None:
        raise SchemaError("acquire_fn is required when prepared_intake=False")
    staging_dir = state / "stage1_staging"
    _assert_no_symlinks_tree(staging_dir, "stage1_staging")
    _clear_dir_contents_nofollow(staging_dir)
    (staging_dir / "data_collected").mkdir(parents=True, exist_ok=True)
    sealed_ok = False
    try:
        acquire_fn(build_stage1_acquisition_prompt(instruction, staging_dir), staging_dir)
        spec_path = seal_stage1_acquisition(staging_dir, app, state, vault)
        sealed_ok = True
    finally:
        _clear_dir_contents_nofollow(staging_dir)
    if sealed_ok:
        _write_staging_audit(staging_dir, state)
    return spec_path


def _run_stage1_provider_cli(provider: str, prompt: str, *, model: str, cwd: Path, cfg_dir: Path, log_path: Path, opts) -> dict[str, Any]:
    common = {
        "model": model, "cwd": cwd, "log_path": log_path, "read_only": False,
        "idle_timeout_s": opts.get("idle_timeout_s"), "extra_env": opts.get("extra_env"),
    }
    if provider == "claude":
        from v3.adapters.claude_cli import run_claude

        return run_claude(prompt, cfg_dir=cfg_dir, max_budget_usd=opts.get("max_budget_usd"), **common)
    if provider == "codex":
        from v3.adapters.codex_cli import run_codex

        return run_codex(prompt, codex_home=cfg_dir, fallback_model=opts.get("fallback_model"), **common)
    if provider == "openai_api":
        from v3.adapters.openai_api import run_openai_api

        return run_openai_api(prompt, cfg_dir=cfg_dir, max_budget_usd=opts.get("max_budget_usd"), **common)
    raise ValueError(f"Unsupported Stage-1 acquisition provider: {provider!r}")


def make_stage1_acquire_fn(args: Any, vault_dir: Path, state_dir: Path | None = None) -> Callable[[str, Path], Mapping[str, Any]]:
    """Build a tagged, process-reaped CLI acquisition callback storing logs strictly under vault_dir."""
    v_root = Path(vault_dir)

    def _acquire(prompt: str, staging_dir: Path) -> Mapping[str, Any]:
        from v3.adapters._proc import reap_tagged_processes_detailed

        s1_logs = v_root / "_stage1_logs"
        cfg_dir, tmp_dir, log_path = s1_logs / "cli_session", s1_logs / "tmp", s1_logs / "v5_stage1_acquire.jsonl"
        for p in (v_root, s1_logs, cfg_dir, tmp_dir, log_path):
            if p.is_symlink():
                raise SchemaError(f"Symlink forbidden in Stage-1 vault/log path: {p}")
        tmp_dir.mkdir(parents=True, exist_ok=True)
        tok, td = f"v5s1_{os.getpid()}_{secrets.token_hex(6)}", str(tmp_dir)
        opts = {
            "idle_timeout_s": getattr(args, "idle_timeout", 480),
            "max_budget_usd": getattr(args, "max_budget_usd", None),
            "extra_env": {"TMPDIR": td, "TEMP": td, "TMP": td, "_V3_RUN_PROC_TOKEN": tok, "_V5_STAGE1_TOKEN": tok},
        }
        try:
            res = _run_stage1_provider_cli(
                str(args.builder), prompt, model=str(args.builder_model),
                cwd=staging_dir, cfg_dir=cfg_dir, log_path=log_path, opts=opts,
            )
        finally:
            reap_tagged_processes_detailed([tok], grace_s=2.0)
            for rt_dir in (tmp_dir, cfg_dir):
                _safe_rmtree_nofollow(rt_dir)
        if int(res.get("rc", 1)) != 0 or bool(res.get("timed_out", False)):
            raise RuntimeError(f"Stage-1 acquisition CLI failed (rc={res.get('rc')}, timed_out={res.get('timed_out')})")
        return res

    return _acquire


def resolve_or_acquire_v5_spec(args: Any, instruction: str, dirs: tuple[Path, Path, Path, Path]) -> Path:
    """Return explicit --v5-spec or execute Stage-1 acquisition / prepared-intake sealing."""
    has_spec = getattr(args, "v5_spec", None) is not None
    prepared = bool(getattr(args, "prepared_intake", False))
    if has_spec and prepared:
        raise SchemaError("--prepared-intake cannot be combined with --v5-spec")
    if has_spec:
        return Path(args.v5_spec)
    app_dir, _log_dir, state_dir, vault_dir = dirs
    acq_fn = None if prepared else make_stage1_acquire_fn(args, vault_dir, state_dir)
    return run_stage1_and_seal(
        instruction, app_dir, state_dir, vault_dir, acquire_fn=acq_fn, prepared_intake=prepared
    )
