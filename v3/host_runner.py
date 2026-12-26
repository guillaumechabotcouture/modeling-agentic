"""Layer-2 host Stage-2a and sealed holdout evaluation runner plus preflight CLI.

Enforces digest continuity, Stage-2a -> holdout violation carry-over, advisory-locked
write-ahead single-look ledger reservation, sticky breach tracking, and live decision
recomputation on cache hits. Imports only Layer-0/1/2 modules. Zero domain literals.
"""
from __future__ import annotations

import json
import os
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Mapping, Sequence

import pandas as pd

from v3.decide import DEFAULT_REQUIRED_INVARIANTS, ExperimentEvidence, StudyDecision, decide
from v3.error_codes import CheckState, ClaimTier, FailureCode, PolicyThresholds, Violation, fail_v, viol_to_dict
from v3.eval_protocol import ProbeConfig, run_multi_lever_probes
from v3.host_brief import run_preflight
from v3.host_confront import (
    _sf,
    derive_cea_caps,
    effective_trials,
    run_holdout_m3b,
    run_stage2a_preview_cea,
    validate_estimand_windows,
)
from v3.host_cleanroom import (
    CleanroomError,
    CleanroomForecastProxy,
    CleanroomPermissionError,
    audit_all_posteriors,
    compute_bundle_digest,
    decision_to_dict,
    load_ensemble_draws,
)
from v3.host_data import HostData, pick_evenly_spaced_draws
from v3.host_ledger import (
    LedgerCorruptError,
    apply_rolling_provenance,
    commit_holdout_facts,
    compute_eval_fingerprint,
    compute_holdout_cfg_fingerprint,
    compute_invariant_states,
    deserialize_invariant_states,
    deserialize_violations,
    draws_identical,
    fold_audit_passed,
    fold_duplicates_full,
    hash_bytes,
    is_vault_isolated,
    ledger_lock,
    load_ledger_strict,
    load_sealed_snapshot_bundle,
    merge_stage2a_into,
    record_tamper_breach,
    release_unscored_holdout_look,
    reserve_holdout_look,
    serialize_invariant_states,
    serialize_violations,
    vault_data_digest,
    write_holdout_outputs,
)
from v3.host_scoring import (
    PPCReplayConfig,
    check_training_ppc_replay,
    estimand_horizon,
    resolve_obs_target_cols,
    resolve_train_ppc_window,
    score_predictions,
)
from v3.lib.v5_audit_helpers import (
    build_holdout_facts_dict,
    collect_fit_provenance,
    digest_mismatch_reason as _digest_mismatch_reason,
    legacy_holdout_cap_viols,
    parse_host_runner_argv,
)
from v3.schema import ManifestV2, ReviewLedger, SchemaError, TrialSpec

__all__ = [
    "CleanroomError",
    "CleanroomForecastProxy",
    "CleanroomPermissionError",
    "HoldoutEvalConfig",
    "HostEvalReceipt",
    "Stage2aEvalConfig",
    "Stage2aEvalReceipt",
    "compute_bundle_digest",
    "evaluate_sealed_holdout_and_scenarios",
    "evaluate_stage2a_bundle",
    "main",
]


@dataclass(frozen=True)
class Stage2aEvalConfig:
    """Typed configuration for host Stage-2a bundle evaluation."""

    origin: Any
    horizon: int | float
    baseline_scenario: str = "baseline"
    active_scenario: str | None = None
    is_deep: bool = True
    obs_train_df: pd.DataFrame | None = None
    obs_rolling_df: pd.DataFrame | None = None
    driver_dfs: Mapping[str, pd.DataFrame] = field(default_factory=dict)
    driver_mode: str = "frozen_at_origin"
    allowed_realized_drivers: frozenset[str] | None = None
    probe_levers: tuple[tuple[str, float | str | None], ...] = ()
    claim_ids: tuple[str, ...] = ()
    policy_claim_ids: tuple[str, ...] = ()
    scored_targets: tuple[str, ...] = ()
    fold_key: str | None = None
    self_abstain: bool = False
    forbidden_roots: tuple[str, ...] = ()
    rolling_forbidden_roots: tuple[str, ...] = ()
    timeout_s: int = 120
    max_ppc_draws: int = 32
    require_fold_posterior: bool = False
    preview_scenarios: tuple[str, ...] = ()
    discount_rate: float = 0.03
    periods_per_year: float = 1.0
    preview_horizon: int | None = None
    has_host_heldout_trial: bool | None = None
    holdout_origin: Any = None


@dataclass(frozen=True)
class Stage2aEvalReceipt:
    """Immutable host Stage-2a evaluation receipt."""

    manifest_ok: bool
    committed_digest: str
    decision: StudyDecision
    violations: tuple[Violation, ...]
    posterior_summary: dict[str, Any]
    train_report: dict[str, Any]
    rolling_report: dict[str, Any]
    probe_summary: dict[str, Any]
    invariant_states: dict[FailureCode, CheckState] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize Stage-2a receipt into a JSON-safe dictionary."""
        return {
            **_ser_receipt(self, ("committed_digest", "posterior_summary", "train_report", "rolling_report", "probe_summary")),
            "manifest_ok": bool(self.manifest_ok), "invariant_states": serialize_invariant_states(self.invariant_states),
        }


@dataclass(frozen=True)
class HoldoutEvalConfig:
    """Typed configuration for host sealed holdout and scenario evaluation."""

    origin: Any
    horizon: int | float
    scenarios: tuple[str, ...] = ("baseline",)
    baseline_scenario: str = "baseline"
    is_deep: bool = True
    obs_train_df: pd.DataFrame | None = None
    obs_holdout_df: pd.DataFrame | None = None
    holdout_csv_path: str | Path | None = None
    driver_dfs: Mapping[str, pd.DataFrame] = field(default_factory=dict)
    driver_mode: str = "frozen_at_origin"
    allowed_realized_drivers: frozenset[str] | None = None
    claim_ids: tuple[str, ...] = ()
    policy_claim_ids: tuple[str, ...] = ()
    scored_targets: tuple[str, ...] = ()
    expected_digest: str | None = None
    stage2a_receipt: Stage2aEvalReceipt | None = None
    review_ledger: ReviewLedger | None = None
    has_cross_family_review: bool = False
    claim_tier_caps: Mapping[str, ClaimTier] = field(default_factory=dict)
    forbidden_roots: tuple[str, ...] = ()
    timeout_s: int = 180
    max_eval_draws: int = 64
    discount_rate: float = 0.03
    periods_per_year: float = 1.0
    preview_horizon: int | None = None
    has_host_heldout_trial: bool | None = None
    policy_information_cutoff: Any = None
    heldout_trial_csv: str | Path | None = None
    trial_specs: tuple[TrialSpec, ...] = ()


@dataclass(frozen=True)
class HostEvalReceipt:
    """Immutable host sealed holdout and scenario projection receipt."""

    committed_digest: str
    cached_receipt: bool
    holdout_looks: int
    holdout_report: dict[str, Any]
    scenarios_csv_path: str
    cea_summary: dict[str, Any]
    decision: StudyDecision
    violations: tuple[Violation, ...]
    scenarios_rows: tuple[dict[str, Any], ...] = ()
    scenarios_sha256: str = ""
    policy_information_cutoff: Any = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize host holdout receipt into a JSON-safe dictionary."""
        return {
            **_ser_receipt(self, ("committed_digest", "holdout_report", "scenarios_csv_path", "cea_summary", "scenarios_sha256")),
            "cached_receipt": bool(self.cached_receipt), "holdout_looks": int(self.holdout_looks),
            **({"policy_information_cutoff": self.policy_information_cutoff} if self.policy_information_cutoff is not None else {}),
        }


@dataclass(frozen=True)
class _CheckFlags:
    manifest_ok: bool = False
    digest_ok: bool = False
    posterior_audited: bool = False
    cleanroom_ran: bool = False
    train_ran: bool = False
    rolling_ran: bool = False
    probes_ran: bool = False
    probes_required: bool = False
    holdout_seal_ok: bool = False
    unsupported_invariants: bool = False


@dataclass(frozen=True)
class _HoldoutCtx:
    app_root: Path
    vault_root: Path
    ledger_file: Path
    manifest: ManifestV2
    digest: str
    eval_fp: str
    cfg: HoldoutEvalConfig
    pol: PolicyThresholds


def _slice_host_data(hd, origin):
    return hd if (hd.observations.empty and not hd.exogenous_drivers) else hd.slice_for_origin(origin)


def _sliced_cfg(c):
    o = c.obs_train_df
    hd = HostData(
        o.copy() if o is not None else pd.DataFrame({"period": []}),
        {k: v.copy() for k, v in c.driver_dfs.items()} if c.driver_dfs else None,
        c.driver_mode, c.allowed_realized_drivers,
    )
    return hd, _slice_host_data(hd, c.origin)


def _load_bundle(app_root):
    try:
        manifest = ManifestV2.from_yaml_file(app_root / "output" / "manifest.yaml")
    except SchemaError as exc:
        return None, None, (FailureCode.SCHEMA_VALIDATION_ERROR, str(exc), False)
    try:
        return manifest, compute_bundle_digest(app_root), None
    except SchemaError as exc:
        return manifest, None, (FailureCode.FROZEN_INTEGRITY_VIOLATION, str(exc), True)


_NO_PROBES = {"ran": False, "levers": {}}


def _ser_receipt(obj, ks):
    return {
        **{k: getattr(obj, k) for k in ks}, "decision": decision_to_dict(obj.decision),
        "violations": [viol_to_dict(v) for v in obj.violations],
    }


def _proxy(app_root, forb, timeout_s):
    return CleanroomForecastProxy(app_root, forbidden_roots=forb, timeout_s=timeout_s)


def _vault_snap(ctx, fn):
    c = ctx.cfg
    return fn(
        ctx.vault_root, obs_holdout_df=c.obs_holdout_df, holdout_csv_path=c.holdout_csv_path,
        heldout_trial_csv=c.heldout_trial_csv, trial_specs=effective_trials(c.trial_specs, ctx.manifest.trials)[0],
    )


def _scens(base, extra):
    return tuple(dict.fromkeys((base, *(s for s in extra if s))))


def _req_codes(manifest):
    vmap = {c.value: c for c in FailureCode}
    known = [vmap[i] for i in manifest.invariants if i in vmap]
    custom = len(known) < len(set(manifest.invariants))
    return tuple(dict.fromkeys((
        *DEFAULT_REQUIRED_INVARIANTS, *known, *((FailureCode.UNVERIFIED_REQUIRED_INVARIANT,) if custom else ())
    ))), custom


def _fc(proxy, draws, sliced, cfg, scens, hor=None):
    return proxy.forecast_batch(
        draws, sliced, origin=cfg.origin, horizon=int(cfg.horizon if hor is None else hor), scenarios=scens, seeds=(0,), overrides=None,
    )


def _score_split(df, obs, split, manifest, sliced, cfg, **kw):
    return score_predictions(
        df, obs, split=split, target_cols=resolve_obs_target_cols(manifest, obs, cfg.scored_targets),
        origin_obs_df=sliced.observations if cfg.obs_train_df is not None else None,
        origin=cfg.origin, manifest=manifest, **kw,
    )


def _run_rolling(proxy, manifest, sub_draws, sliced, cfg, pol, fold_meta=(None, False, False, {}, False)):
    if (obs_r := cfg.obs_rolling_df) is None:
        return None, {}, [], False
    eff_key, fold_audited, draws_distinct, fit_meta, fit_exceeds = fold_meta
    if eff_key is None and cfg.require_fold_posterior:
        return None, {"split": "rolling", "rolling_mode": "missing_fold_posterior", "independent_out_of_sample": False}, [
            Violation(FailureCode.UNVERIFIED_REQUIRED_INVARIANT, CheckState.UNVERIFIED, "rolling:fold_key", detail="missing fold_key")
        ], False
    try:
        pred = _fc(proxy, sub_draws, sliced, cfg, (cfg.baseline_scenario,))
    except CleanroomError as exc:
        return None, {}, [fail_v(exc.failure_code, "rolling:cleanroom", str(exc))], False
    if "scenario" in pred.columns:
        pred = pred.loc[pred["scenario"] == cfg.baseline_scenario]
    indep = bool(eff_key is not None and fold_audited and draws_distinct and not fit_exceeds)
    rep = _score_split(pred, obs_r, "rolling", manifest, sliced, cfg, policy=pol, independent_oos=indep)
    r_dict = {**rep.to_dict(), **fit_meta}
    pv = apply_rolling_provenance(r_dict, eff_key, cfg.require_fold_posterior, (fold_audited, draws_distinct), fit_exceeds=fit_exceeds)
    return pred, r_dict, [*rep.violations, *pv], True


def _run_train_ppc(proxy, manifest, draws, hd, cfg, pol):
    if (obs_t := cfg.obs_train_df) is None:
        return None, [], False
    po, ph = resolve_train_ppc_window(obs_t, cfg.origin, cfg.horizon)
    try:
        ppc_data = _slice_host_data(hd, po)
    except SchemaError as exc:
        return None, [_sf("train_ppc:origin", exc)], False
    t_cols = tuple(resolve_obs_target_cols(manifest, obs_t, cfg.scored_targets))
    rep = check_training_ppc_replay(
        proxy, manifest, draws, ppc_data,
        cfg=PPCReplayConfig(po, ph, cfg.baseline_scenario, obs_t, cfg.max_ppc_draws, 0, t_cols), policy=pol,
    )
    bad = (FailureCode.CLEANROOM_REPLAY_MISMATCH, FailureCode.HOLDOUT_EXPOSURE_BREACH)
    return rep, list(rep.violations), not any(v.code in bad for v in rep.violations)


_REAL_CLEANROOM_PROXY = CleanroomForecastProxy


def _avail_cpus():
    try:
        return len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 2)
    except OSError:
        return os.cpu_count() or 2


def _cr_workers(proxy, cap=4):
    return max(1, min(int(cap), _avail_cpus())) if type(proxy) is _REAL_CLEANROOM_PROXY else 1


def _probe_err_to_viol(job_key, exc):
    if not isinstance(exc, CleanroomError):
        raise exc
    tag = job_key.split(":", 1)[1] if job_key.startswith("price2:") else job_key
    return fail_v(exc.failure_code, f"probe:{tag}", str(exc))


def _run_probes(proxy, manifest, draws, sliced, cfg, pol, *, max_workers=1):
    if not cfg.active_scenario or not cfg.probe_levers:
        return dict(_NO_PROBES), [], False
    p_draws = pick_evenly_spaced_draws(draws, 4)
    lids = tuple(dict.fromkeys(lid for lid, _ in cfg.probe_levers))
    if len(lids) != len(cfg.probe_levers):
        return dict(_NO_PROBES), [_sf("probe:levers", "duplicate lever_id in probe_levers")], False
    cfgs = [
        ProbeConfig(cfg.origin, int(cfg.horizon), cfg.baseline_scenario, cfg.active_scenario, lid, uc, lever_ids=lids)
        for lid, uc in cfg.probe_levers
    ]
    try:
        l_res, viols = run_multi_lever_probes(
            proxy, manifest, p_draws, sliced, cfgs, pol, max_workers=max_workers, error_mapper=_probe_err_to_viol,
        )
        return {"ran": True, "levers": l_res}, viols, True
    except CleanroomError as exc:
        l_res = {lid: {"passed": False, "n_violations": 1} for lid in lids}
        return {"ran": True, "levers": l_res}, [fail_v(exc.failure_code, f"probe:{lids[0]}", str(exc))], False


def _run_stage2a_cea_preview(proxy, manifest, draws, sliced, cfg):
    extra = cfg.preview_scenarios or ([cfg.active_scenario] if cfg.active_scenario else ())
    scens = _scens(cfg.baseline_scenario, extra)
    if not extra and all(t.is_heldout for t in manifest.trials):
        return None, []
    hor = max(
        int(cfg.horizon), int(cfg.preview_horizon or 0),
        estimand_horizon(manifest, cfg.origin, periods_per_year=cfg.periods_per_year),
    )
    try:
        prev_df = _fc(proxy, pick_evenly_spaced_draws(draws, min(16, cfg.max_ppc_draws)), sliced, cfg, scens, hor)
    except Exception as exc:
        v = [fail_v(exc.failure_code, "stage2a:cea_preview", str(exc))] if isinstance(exc, CleanroomPermissionError) else []
        return {"available": False, "error": str(exc)}, v
    return run_stage2a_preview_cea(prev_df, manifest, cfg, scens)


def _prep_rolling_draws(app_root, manifest, draws, cfg, post_sum):
    k = cfg.fold_key
    if k is None and (cfg.obs_rolling_df is None or not fold_audit_passed(manifest, post_sum, "rolling")):
        return draws, (None, False, False, {}, False)
    if k is not None and (not isinstance(k, str) or not k.strip()):
        raise SchemaError(f"fold_key must be a non-empty string, got {k!r}")
    k = k or "rolling"
    rd = load_ensemble_draws(app_root, manifest, max(cfg.max_ppc_draws, 8), fold_key=k)
    fm, ex = collect_fit_provenance(app_root, manifest, k, cfg.origin)
    distinct = not (draws_identical(draws, rd) or fold_duplicates_full(app_root, manifest, k))
    return rd, (k, fold_audit_passed(manifest, post_sum, k), distinct, fm, ex)


def _dispatch_stage2a_checks(proxy, r_proxy, manifest, draws, r_sub, data_pair, cfg_pol):
    hd, sliced = data_pair
    cfg, pol, f_meta = cfg_pol
    w_top = _cr_workers(proxy, cap=3)
    w_probe = max(1, min(4, _avail_cpus() - 2)) if w_top > 1 else 1
    fns = (
        lambda: _run_rolling(r_proxy, manifest, r_sub, sliced, cfg, pol, f_meta),
        lambda: _run_train_ppc(proxy, manifest, draws, hd, cfg, pol),
        lambda: _run_probes(proxy, manifest, draws, sliced, cfg, pol, max_workers=w_probe),
    )
    if w_top > 1:
        with ThreadPoolExecutor(max_workers=w_top) as pool:
            return tuple(f.result() for f in [pool.submit(fn) for fn in fns])
    return tuple(fn() for fn in fns)


def _run_stage2a_cr(app_root, manifest, draws, cfg, pol, post_sum):
    proxy = _proxy(app_root, cfg.forbidden_roots, cfg.timeout_s)
    r_forb = (*cfg.forbidden_roots, *cfg.rolling_forbidden_roots, str((app_root / "data_collected").resolve()))
    try:
        hd, sliced = _sliced_cfg(cfg)
        r_draws, f_meta = _prep_rolling_draws(app_root, manifest, draws, cfg, post_sum)
    except Exception as exc:
        return None, {}, dict(_NO_PROBES), [_sf("stage2a:prep", exc)], (False, False, False)
    r_sub = pick_evenly_spaced_draws(r_draws, cfg.max_ppc_draws)
    will_run_cr = cfg.obs_train_df is not None or cfg.obs_rolling_df is not None or bool(cfg.probe_levers)
    (_, r_dict, vr, ran_r), (t_rep, vt, ran_t), (p_sum, vp, ran_p) = _dispatch_stage2a_checks(
        proxy, _proxy(app_root, r_forb, cfg.timeout_s), manifest, draws, r_sub, (hd, sliced), (cfg, pol, f_meta),
    )
    viols, ran_cr = [*vr, *vt, *vp], ran_r or ran_t or ran_p
    if not (ran_cr or will_run_cr):
        try:
            smoke_df = _fc(proxy, draws.iloc[:1].reset_index(drop=True), sliced, cfg, (cfg.baseline_scenario,))
            ran_cr = True
            if smoke_df.empty:
                viols.append(_sf("stage2a:smoke", "empty smoke forecast"))
        except CleanroomError as exc:
            viols.append(fail_v(exc.failure_code, "stage2a:smoke", str(exc)))
    if ran_cr:
        cea_prev, cea_bv = _run_stage2a_cea_preview(proxy, manifest, draws, sliced, cfg)
        if cea_prev is not None:
            p_sum["stage2a_cea_preview"] = cea_prev
        viols.extend(cea_bv)
    return t_rep, r_dict, p_sum, viols, (ran_cr, ran_r, ran_p)


def _s2a_ev(cfg, dig, ist, req=DEFAULT_REQUIRED_INVARIANTS):
    return ExperimentEvidence(
        cfg.claim_ids, cfg.policy_claim_ids, dig, cfg.is_deep, cfg.self_abstain,
        required_invariants=tuple(req), invariant_states=dict(ist),
    )


_ESTIMAND_TOKEN_RE = re.compile(r"^[^{}\s|]+$")


def _check_s2a_manifest(manifest, config):
    viols, retro_ids = validate_estimand_windows(manifest, config.holdout_origin)
    if bad_eids := [e.estimand_id for e in manifest.estimands if not _ESTIMAND_TOKEN_RE.fullmatch(e.estimand_id)]:
        viols.append(_sf("stage2a:estimands", f"estimand_id must be a clean token without whitespace/braces/'|': {bad_eids[:3]}"))
    if config.has_host_heldout_trial is False and any(t.is_heldout for t in manifest.trials):
        viols.append(_sf("stage2a:trials", "manifest declares is_heldout trial without host trial CSV"))
    return viols, retro_ids


def evaluate_stage2a_bundle(
    app_dir: str | Path,
    config: Stage2aEvalConfig,
    *,
    policy: PolicyThresholds | None = None,
) -> Stage2aEvalReceipt:
    """Validate manifest, audit posteriors, and run cleanroom PPC/rolling/probe checks."""
    pol, app_root = (policy or PolicyThresholds()), Path(app_dir).resolve()
    manifest, digest, err = _load_bundle(app_root)
    if err:
        code, det, m_ok = err
        viol = fail_v(code, "stage2a", det)
        ist = compute_invariant_states([viol], _CheckFlags(manifest_ok=m_ok, holdout_seal_ok=True))
        return Stage2aEvalReceipt(
            m_ok, "invalid:unsealed", decide(pol, _s2a_ev(config, "invalid:unsealed", ist), [viol]), (viol,),
            {"all_passed": False, "hypotheses": {}}, {}, {}, dict(_NO_PROBES), ist,
        )
    post_v, post_sum = audit_all_posteriors(app_root, manifest, pol, config.is_deep)
    est_v, retro_ids = _check_s2a_manifest(manifest, config)
    viols, t_rep, r_dict, p_sum, flags_t = [*post_v, *est_v], None, {}, dict(_NO_PROBES), (False, False, False)
    draws = pd.DataFrame()
    try:
        draws = load_ensemble_draws(app_root, manifest, max(config.max_ppc_draws, 8))
    except Exception as exc:
        viols.append(_sf("posterior:draws", f"draw load failed: {exc}"))
    if not draws.empty:
        t_rep, r_dict, p_sum, cr_v, flags_t = _run_stage2a_cr(app_root, manifest, draws, config, pol, post_sum)
        viols.extend(cr_v)
    if retro_ids:
        p_sum["retrospective_window_unsupported"] = list(retro_ids)
    req_inv, has_custom = _req_codes(manifest)
    flags = _CheckFlags(
        True, True, True, flags_t[0], t_rep is not None, *flags_t[1:],
        bool(config.policy_claim_ids or config.probe_levers), True, has_custom,
    )
    ist = compute_invariant_states(viols, flags, req_inv)
    return Stage2aEvalReceipt(
        True, digest, decide(pol, _s2a_ev(config, digest, ist, req_inv), viols), tuple(viols), post_sum,
        t_rep.to_dict() if t_rep is not None else {}, r_dict, p_sum, ist,
    )


# ---------------------------------------------------------------------------
# Transactional Single-Look Sealed Holdout & Scenario Runner
# ---------------------------------------------------------------------------


def _decide_holdout(cfg, pol, digest, viols, ist, req_inv=DEFAULT_REQUIRED_INVARIANTS, *, cea=None):
    caps, u_caps = derive_cea_caps(cfg, cea)
    return decide(pol, ExperimentEvidence(
        cfg.claim_ids, cfg.policy_claim_ids, digest, cfg.is_deep, required_invariants=tuple(req_inv),
        invariant_states=dict(ist), has_cross_family_review=cfg.has_cross_family_review,
        claim_tier_caps=caps, ungrounded_assumption_caps=u_caps,
    ), viols, review_ledger=cfg.review_ledger)


def _empty_holdout_receipt(cfg, pol, digest, viols, ist, *, looks=0, dec=None):
    return HostEvalReceipt(
        digest, False, looks, {}, "", {},
        dec if dec is not None else _decide_holdout(cfg, pol, digest, viols, ist),
        tuple(viols), policy_information_cutoff=cfg.policy_information_cutoff,
    )


def _invalid_holdout(code, detail, cfg, pol, digest="invalid:holdout", looks=0):
    viol = fail_v(code, "holdout", detail)
    return _empty_holdout_receipt(cfg, pol, digest, (viol,), compute_invariant_states([viol], _CheckFlags()), looks=looks)


def _run_holdout_cr(ctx, obs_h, trial_bundle, *, scored=None):
    c = ctx.cfg
    viols, _ = audit_all_posteriors(ctx.app_root, ctx.manifest, ctx.pol, c.is_deep)
    if obs_h is None:
        viols.append(fail_v(FailureCode.INCOMPLETE_PRE_UNLOCK_SEAL, "sealed_holdout", "missing sealed holdout data"))
    try:
        draws = load_ensemble_draws(ctx.app_root, ctx.manifest, c.max_eval_draws)
        _, sliced = _sliced_cfg(c)
    except Exception as exc:
        return None, None, {}, [*viols, _sf("holdout:prep", exc)], False
    extra = (str(ctx.vault_root), str(ctx.ledger_file.resolve()), *(
        str(Path(r).resolve()) for r in (c.holdout_csv_path, c.heldout_trial_csv) if r and str(r).strip()
    ))
    scens, proxy = _scens(c.baseline_scenario, c.scenarios), _proxy(ctx.app_root, (*c.forbidden_roots, *extra), c.timeout_s)
    eval_hor = estimand_horizon(ctx.manifest, c.origin, periods_per_year=c.periods_per_year, min_horizon=c.horizon)
    try:
        scen_df = _fc(proxy, draws, sliced, c, scens, eval_hor)
    except Exception as exc:
        code = exc.failure_code if isinstance(exc, CleanroomError) else FailureCode.CLEANROOM_REPLAY_MISMATCH
        return None, None, {}, [*viols, fail_v(code, "holdout:cleanroom", str(exc))], False
    if scored is not None:
        scored[0] = True
    if obs_h is None:
        h_rep, hv = None, []
    else:
        b_df = scen_df[scen_df["scenario"] == c.baseline_scenario] if "scenario" in scen_df.columns else scen_df
        h_rep = _score_split(b_df, obs_h, "holdout", ctx.manifest, sliced, c, policy=ctx.pol)
        hv = h_rep.violations
    s_df, cea, m3b_v = run_holdout_m3b(ctx, proxy, scen_df, draws, sliced, trial_bundle, horizon=eval_hor)
    return h_rep, s_df, cea, [*viols, *hv, *m3b_v], True


def _write_receipt_final(app_root, draft, scen_df, *, preserve_receipt=False):
    scen_path, final_sha = write_holdout_outputs(app_root, draft, scen_df, preserve_receipt=preserve_receipt)
    return replace(draft, scenarios_csv_path=scen_path, scenarios_sha256=final_sha)


def _recompute_cached(ctx, facts, ledger, *, legacy_replay=False):
    g, c = facts.get, ctx.cfg
    bv = [*deserialize_violations(g("violations", ())), *(legacy_holdout_cap_viols(facts, ctx.pol) if legacy_replay else ())]
    sv, ist = merge_stage2a_into(bv, deserialize_invariant_states(g("invariant_states", {})), c.stage2a_receipt)
    if br := bool(ledger.get("breach")):
        reasons = "; ".join(str(r) for r in ledger.get("breach_reasons", ("prior breach",)))
        sv.append(fail_v(FailureCode.HOLDOUT_EXPOSURE_BREACH, "sealed_holdout:sticky_breach", reasons))
        ist[FailureCode.HOLDOUT_EXPOSURE_BREACH] = CheckState.FAIL
    cea = dict(g("cea_summary", {}))
    dec = _decide_holdout(c, ctx.pol, ctx.digest, sv, ist, _req_codes(ctx.manifest)[0], cea=cea)
    rows = tuple(g("scenarios_rows", ()))
    sdf = pd.DataFrame(rows, columns=list(g("scenarios_cols", ())) or None) if (rows and not br) else None
    draft = HostEvalReceipt(
        ctx.digest, True, int(ledger.get("holdout_looks", 1)), dict(g("holdout_report", {})), str(g("scenarios_csv_path", "")),
        cea, dec, tuple(sv), rows, str(g("scenarios_sha256", "")), g("policy_information_cutoff", c.policy_information_cutoff),
    )
    return _write_receipt_final(ctx.app_root, draft, sdf, preserve_receipt=br)


def _tampered_holdout(ctx, ledger, reason):
    looks, _ = record_tamper_breach(ctx.ledger_file, ledger, digest=ctx.digest, reason=reason)
    viols = (
        fail_v(FailureCode.HOLDOUT_EXPOSURE_BREACH, "sealed_holdout:digest_change", reason, float(looks), 1.0),
        fail_v(FailureCode.FROZEN_INTEGRITY_VIOLATION, "sealed_holdout:tamper", reason),
    )
    receipt = _empty_holdout_receipt(
        ctx.cfg, ctx.pol, ctx.digest, viols, compute_invariant_states(viols, _CheckFlags(manifest_ok=True)), looks=looks,
    )
    write_holdout_outputs(ctx.app_root, receipt, None, preserve_receipt=True)
    return receipt


def _commit_scored_look(ctx, ledger, scored, dec, merged_v, ist):
    h_rep, scen_df, cea, v_dig = scored
    s_rows, s_cols, s_sha, out_csv = (
        tuple(scen_df.to_dict(orient="records")), tuple(str(c) for c in scen_df.columns),
        hash_bytes(scen_df.to_csv(index=False).encode("utf-8")), str(ctx.app_root / "output" / "scenarios.csv"),
    ) if (scen_df is not None and not scen_df.empty) else ((), (), "", "")
    c = ctx.cfg
    cutoff = c.policy_information_cutoff
    facts = build_holdout_facts_dict(
        h_rep, cea, (out_csv, s_rows, s_sha, s_cols), serialize_violations(merged_v), serialize_invariant_states(ist), cutoff,
    )
    commit_holdout_facts(
        ctx.ledger_file, ledger, digest=ctx.digest,
        eval_fingerprint=compute_eval_fingerprint({"cfg_fp": ctx.eval_fp}, v_dig), facts=facts,
    )
    draft = HostEvalReceipt(ctx.digest, False, 1, facts["holdout_report"], out_csv, cea, dec, tuple(merged_v), s_rows, s_sha, cutoff)
    return _write_receipt_final(ctx.app_root, draft, scen_df)


def _rel_look(ctx, ledger, reason):
    release_unscored_holdout_look(ctx.ledger_file, ledger, digest=ctx.digest, reason=reason)


def _execute_first_look(ctx, ledger):
    reserve_holdout_look(ctx.ledger_file, ledger, digest=ctx.digest, eval_fingerprint=ctx.eval_fp)
    scored = [False]
    try:
        obs_h, v_dig, trial_bundle = _vault_snap(ctx, load_sealed_snapshot_bundle)
        if trial_bundle[1]:
            _rel_look(ctx, ledger, f"trial_csv_invalid:{trial_bundle[1]}")
            return _invalid_holdout(
                FailureCode.SCHEMA_VALIDATION_ERROR, trial_bundle[1], ctx.cfg, ctx.pol,
                ctx.digest, looks=int(ledger.get("holdout_looks", 0)),
            )
        h_rep, scen_df, cea, viols, ran_cr = _run_holdout_cr(ctx, obs_h, trial_bundle, scored=scored)
    except Exception as exc:
        if not scored[0]:
            try:
                _rel_look(ctx, ledger, f"eval_error:{type(exc).__name__}")
            except Exception:
                pass
        raise
    req_inv, has_custom = _req_codes(ctx.manifest)
    c = ctx.cfg
    flags = _CheckFlags(True, True, True, ran_cr, holdout_seal_ok=h_rep is not None, unsupported_invariants=has_custom)
    merged_v, ist = merge_stage2a_into(viols, compute_invariant_states(viols, flags, req_inv), c.stage2a_receipt)
    dec = _decide_holdout(c, ctx.pol, ctx.digest, merged_v, ist, req_inv, cea=cea)
    if not ran_cr and h_rep is None and not any(v.code == FailureCode.HOLDOUT_EXPOSURE_BREACH for v in viols):
        _rel_look(ctx, ledger, "; ".join(v.detail for v in viols[:3]) or "cleanroom failed")
        return _empty_holdout_receipt(c, ctx.pol, ctx.digest, merged_v, ist, looks=int(ledger.get("holdout_looks", 0)), dec=dec)
    return _commit_scored_look(ctx, ledger, (h_rep, scen_df, cea, v_dig), dec, merged_v, ist)


def _replay_committed(ctx, facts, ledger):
    vd = _vault_snap(ctx, vault_data_digest)
    sfp, fp = facts.get("eval_fingerprint"), lambda k: compute_eval_fingerprint({"cfg_fp": k}, vd)
    if sfp == fp(ctx.eval_fp):
        return _recompute_cached(ctx, facts, ledger)
    leg = compute_holdout_cfg_fingerprint(ctx.cfg, ctx.pol, legacy_defaults=True)
    return _recompute_cached(ctx, facts, ledger, legacy_replay=True) if (leg is not None and sfp == fp(leg)) else _tampered_holdout(
        ctx, ledger, "eval config/vault changed on replay"
    )


def evaluate_sealed_holdout_and_scenarios(
    app_dir: str | Path,
    vault_dir: str | Path,
    ledger_path: str | Path,
    config: HoldoutEvalConfig,
    *,
    policy: PolicyThresholds | None = None,
) -> HostEvalReceipt:
    """Evaluate frozen bundle once against physically isolated sealed holdout under an advisory lock."""
    pol = policy or PolicyThresholds()
    app_root, vault_root, ledger_file = Path(app_dir).resolve(), Path(vault_dir).resolve(), Path(ledger_path)
    if not is_vault_isolated(app_root, vault_root, config.holdout_csv_path, config.heldout_trial_csv):
        return _invalid_holdout(FailureCode.HOLDOUT_EXPOSURE_BREACH, "vault_dir overlaps app_dir", config, pol)
    manifest, digest, err = _load_bundle(app_root)
    if err:
        return _invalid_holdout(FailureCode.SCHEMA_VALIDATION_ERROR, err[1], config, pol)
    ctx = _HoldoutCtx(app_root, vault_root, ledger_file, manifest, digest, compute_holdout_cfg_fingerprint(config, pol) or "", config, pol)
    with ledger_lock(ledger_file):
        try:
            ledger = load_ledger_strict(ledger_file)
        except LedgerCorruptError as exc:
            return _invalid_holdout(FailureCode.HOLDOUT_EXPOSURE_BREACH, str(exc), config, pol, digest=digest)
        looks, st = int(ledger.get("holdout_looks", 0)), ledger.get("status")
        mismatch = _digest_mismatch_reason(digest, config)
        if mismatch is not None:
            return _tampered_holdout(ctx, ledger, mismatch) if looks >= 1 else _invalid_holdout(
                FailureCode.FROZEN_INTEGRITY_VIOLATION, mismatch, config, pol, digest=digest
            )
        if digest in (fmap := ledger.get("facts", {})) and st == "committed":
            return _replay_committed(ctx, fmap[digest], ledger)
        if st == "in_progress" or looks >= 1:
            msg = "interrupted prior holdout look" if st == "in_progress" else f"refusing digest {digest} != {ledger.get('first_digest')}"
            return _tampered_holdout(ctx, ledger, msg)
        return _execute_first_look(ctx, ledger)


def _preflight_probes_adapter(app_root, manifest, draws, pol, opts):
    cfg = Stage2aEvalConfig(
        origin=opts["origin"], horizon=int(opts["horizon"]), baseline_scenario=opts.get("baseline") or "baseline",
        active_scenario=opts["active"], probe_levers=tuple((lid, None) for lid in manifest.contract_levers),
        timeout_s=int(opts["timeout_s"]),
    )
    hd = HostData(pd.DataFrame({"period": []}), None, "frozen_at_origin", None)
    return _run_probes(_proxy(app_root, (), cfg.timeout_s), manifest, draws, hd, cfg, pol)[:2]


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint supporting `python -m v3.host_runner preflight <app_dir>`."""
    args, p_opts = parse_host_runner_argv(argv)
    if args.command != "preflight":
        return 1
    result, rc = run_preflight(
        Path(args.app_dir), smoke=bool(args.smoke), is_deep=not bool(args.standard),
        timeout_s=int(args.timeout), probe_opts=p_opts, probes_fn=_preflight_probes_adapter,
    )
    print(json.dumps(result, indent=2, sort_keys=True))
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
