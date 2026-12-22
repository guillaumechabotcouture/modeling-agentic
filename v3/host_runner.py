"""Layer-2 host Stage-2a and sealed holdout evaluation runner plus preflight CLI.

Enforces digest continuity, Stage-2a -> holdout violation carry-over, advisory-locked
write-ahead single-look ledger reservation, sticky breach tracking, and live decision
recomputation on cache hits. Imports only Layer-0/1/2 modules. Zero domain literals.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from v3.decide import DEFAULT_REQUIRED_INVARIANTS, ExperimentEvidence, StudyDecision, decide
from v3.error_codes import CheckState, ClaimTier, FailureCode, PolicyThresholds, Violation
from v3.eval_protocol import ProbeConfig, run_perturbation_probes
from v3.host_brief import run_preflight
from v3.host_cleanroom import (
    CleanroomError,
    CleanroomForecastProxy,
    CleanroomPermissionError,
    audit_all_posteriors,
    compute_bundle_digest,
    decision_to_dict,
    load_ensemble_draws,
    viol_to_dict,
)
from v3.host_data import HostData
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
    load_sealed_snapshot,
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
    resolve_obs_target_cols,
    resolve_train_ppc_window,
    score_predictions,
    summarize_scenarios,
)
from v3.lib.v5_audit_helpers import (
    build_holdout_facts_dict,
    collect_fit_provenance,
    digest_mismatch_reason as _digest_mismatch_reason,
    legacy_holdout_cap_viols,
    parse_host_runner_argv,
)
from v3.schema import ManifestV2, ReviewLedger, SchemaError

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

def _fail(code, subject, detail, observed=None, limit=None):
    return Violation(code, CheckState.FAIL, subject, observed=observed, limit=limit, detail=detail)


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
            "manifest_ok": bool(self.manifest_ok), "committed_digest": self.committed_digest,
            "decision": decision_to_dict(self.decision), "violations": [viol_to_dict(v) for v in self.violations],
            "posterior_summary": self.posterior_summary, "train_report": self.train_report,
            "rolling_report": self.rolling_report, "probe_summary": self.probe_summary,
            "invariant_states": serialize_invariant_states(self.invariant_states),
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
    policy_information_cutoff: Any = None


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
        out = {
            "committed_digest": self.committed_digest, "cached_receipt": bool(self.cached_receipt),
            "holdout_looks": int(self.holdout_looks), "holdout_report": self.holdout_report,
            "scenarios_csv_path": self.scenarios_csv_path, "cea_summary": self.cea_summary,
            "decision": decision_to_dict(self.decision), "violations": [viol_to_dict(v) for v in self.violations],
            "scenarios_sha256": self.scenarios_sha256,
        }
        if self.policy_information_cutoff is not None:
            out["policy_information_cutoff"] = self.policy_information_cutoff
        return out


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


def _host_data(obs_df, driver_dfs, driver_mode, allowed_drv):
    obs = obs_df.copy() if obs_df is not None else pd.DataFrame({"period": []})
    drv = {k: v.copy() for k, v in driver_dfs.items()} if driver_dfs else None
    return HostData(obs, drv, driver_mode, allowed_drv)


def _slice_host_data(hd, origin):
    return hd if (hd.observations.empty and not hd.exogenous_drivers) else hd.slice_for_origin(origin)


def _req_codes(manifest):
    valid = {c.value: c for c in FailureCode}
    known = [valid[i] for i in manifest.invariants if i in valid]
    has_custom = any(i not in valid for i in manifest.invariants)
    extra = (FailureCode.UNVERIFIED_REQUIRED_INVARIANT,) if has_custom else ()
    return tuple(dict.fromkeys((*DEFAULT_REQUIRED_INVARIANTS, *known, *extra))), has_custom


def _pick_draws(draws, max_n):
    if len(draws) <= max_n:
        return draws.reset_index(drop=True)
    return draws.iloc[np.linspace(0, len(draws) - 1, max(1, int(max_n)), dtype=int)].reset_index(drop=True)


# ---------------------------------------------------------------------------
# Stage-2a Bundle Evaluation
# ---------------------------------------------------------------------------


def _run_rolling(proxy, manifest, sub_draws, sliced, cfg, pol, fold_meta=(None, False, False, {}, False)):
    if cfg.obs_rolling_df is None:
        return None, {}, [], False
    eff_key, fold_audited, draws_distinct = fold_meta[0], fold_meta[1], fold_meta[2]
    fit_meta = fold_meta[3] if len(fold_meta) > 3 else {}
    fit_exceeds = bool(fold_meta[4]) if len(fold_meta) > 4 else False
    if eff_key is None and cfg.require_fold_posterior:
        viol = Violation(
            FailureCode.UNVERIFIED_REQUIRED_INVARIANT, CheckState.UNVERIFIED, "rolling:fold_key",
            detail="obs_rolling_df requires fold_key / fold_posteriors for out-of-sample rolling validation",
        )
        return None, {"split": "rolling", "rolling_mode": "missing_fold_posterior", "independent_out_of_sample": False}, [viol], False
    try:
        pred = proxy.forecast_batch(
            sub_draws, sliced, origin=cfg.origin, horizon=int(cfg.horizon),
            scenarios=(cfg.baseline_scenario,), seeds=(0,), overrides=None,
        )
    except CleanroomError as exc:
        return None, {}, [_fail(exc.failure_code, "rolling:cleanroom", str(exc))], False
    if "scenario" in pred.columns:
        pred = pred.loc[pred["scenario"] == cfg.baseline_scenario].copy()
    t_cols = resolve_obs_target_cols(manifest, cfg.obs_rolling_df, cfg.scored_targets)
    is_oos = bool(eff_key is not None and fold_audited and draws_distinct and not fit_exceeds)
    orig_obs = sliced.observations if cfg.obs_train_df is not None else None
    rep = score_predictions(
        pred, cfg.obs_rolling_df, split="rolling", target_cols=t_cols, policy=pol,
        independent_oos=is_oos, origin_obs_df=orig_obs, origin=cfg.origin,
    )
    r_dict = {**rep.to_dict(), **fit_meta}
    prov_v = apply_rolling_provenance(
        r_dict, eff_key, cfg.require_fold_posterior, (fold_audited, draws_distinct), fit_exceeds=fit_exceeds
    )
    return pred, r_dict, list(rep.violations) + prov_v, True


def _run_train_ppc(proxy, manifest, draws, hd, cfg, pol):
    if cfg.obs_train_df is None:
        return None, [], False
    t_cols = resolve_obs_target_cols(manifest, cfg.obs_train_df, cfg.scored_targets)
    ppc_origin, ppc_horizon = resolve_train_ppc_window(cfg.obs_train_df, cfg.origin, cfg.horizon)
    try:
        ppc_data = _slice_host_data(hd, ppc_origin)
    except SchemaError as exc:
        return None, [_fail(FailureCode.SCHEMA_VALIDATION_ERROR, "train_ppc:origin", str(exc))], False
    ppc_cfg = PPCReplayConfig(
        ppc_origin, ppc_horizon, cfg.baseline_scenario, cfg.obs_train_df, cfg.max_ppc_draws, 0, tuple(t_cols)
    )
    rep = check_training_ppc_replay(proxy, manifest, draws, ppc_data, cfg=ppc_cfg, policy=pol)
    bad = {FailureCode.CLEANROOM_REPLAY_MISMATCH, FailureCode.HOLDOUT_EXPOSURE_BREACH}
    return rep, list(rep.violations), not any(v.code in bad for v in rep.violations)


def _run_probes(proxy, manifest, draws, sliced, cfg, pol):
    if not cfg.active_scenario or not cfg.probe_levers:
        return {"ran": False, "levers": {}}, [], False
    p_draws, viols, lever_res, ran_any = _pick_draws(draws, 4), [], {}, False
    all_lids = tuple(dict.fromkeys(lid for lid, _ in cfg.probe_levers))
    for lid, ucost in cfg.probe_levers:
        pcfg = ProbeConfig(
            cfg.origin, int(cfg.horizon), cfg.baseline_scenario, cfg.active_scenario, lid, ucost, lever_ids=all_lids
        )
        try:
            lv = run_perturbation_probes(proxy, manifest, p_draws, sliced, pcfg, pol)
            ran_any = True
        except CleanroomError as exc:
            lv = [_fail(exc.failure_code, f"probe:{lid}", str(exc))]
        lever_res[lid] = {"passed": len(lv) == 0, "n_violations": len(lv)}
        viols.extend(lv)
    return {"ran": True, "levers": lever_res}, viols, ran_any


def _run_stage2a_cea_preview(proxy, manifest, draws, sliced, cfg):
    extra = cfg.preview_scenarios if cfg.preview_scenarios else ((cfg.active_scenario,) if cfg.active_scenario else ())
    scens = tuple(dict.fromkeys((cfg.baseline_scenario, *(s for s in extra if s))))
    if not extra:
        return None, []
    try:
        prev_df = proxy.forecast_batch(
            _pick_draws(draws, min(16, cfg.max_ppc_draws)), sliced,
            origin=cfg.origin, horizon=int(cfg.horizon), scenarios=scens, seeds=(0,), overrides=None,
        )
    except CleanroomPermissionError as exc:
        return {"available": False, "error": str(exc)}, [_fail(exc.failure_code, "stage2a:cea_preview", str(exc))]
    except Exception as exc:
        return {"available": False, "error": str(exc)}, []
    _, cea, c_viols = summarize_scenarios(
        prev_df, manifest, baseline_scenario=cfg.baseline_scenario,
        discount_rate=cfg.discount_rate, periods_per_year=cfg.periods_per_year,
        expected_scenarios=scens, origin=cfg.origin,
    )
    schema_bv = [v for v in c_viols if v.code == FailureCode.SCHEMA_VALIDATION_ERROR]
    return {**cea, "preview_scenarios": list(scens), "violations": [viol_to_dict(v) for v in c_viols]}, schema_bv


def _prep_rolling_draws(app_root, manifest, draws, cfg, post_sum):
    eff_key = cfg.fold_key
    if eff_key is None:
        if cfg.obs_rolling_df is not None and fold_audit_passed(manifest, post_sum, "rolling"):
            eff_key = "rolling"
        else:
            return draws, (None, False, False, {}, False)
    elif not isinstance(eff_key, str) or not eff_key.strip():
        raise SchemaError(f"fold_key must be a non-empty string, got {eff_key!r}")
    r_draws = load_ensemble_draws(app_root, manifest, max(cfg.max_ppc_draws, 8), fold_key=eff_key)
    fit_meta, fit_exceeds = collect_fit_provenance(app_root, manifest, eff_key, cfg.origin)
    is_dup = draws_identical(draws, r_draws) or fold_duplicates_full(app_root, manifest, eff_key)
    return r_draws, (eff_key, fold_audit_passed(manifest, post_sum, eff_key), not is_dup, fit_meta, fit_exceeds)


def _run_stage2a_smoke(proxy, draws, sliced, cfg):
    try:
        smoke_df = proxy.forecast_batch(
            draws.iloc[:1].reset_index(drop=True), sliced, origin=cfg.origin,
            horizon=int(cfg.horizon), scenarios=(cfg.baseline_scenario,), seeds=(0,), overrides=None,
        )
    except CleanroomError as exc:
        return [_fail(exc.failure_code, "stage2a:smoke", str(exc))], False
    if smoke_df.empty:
        return [_fail(FailureCode.SCHEMA_VALIDATION_ERROR, "stage2a:smoke", "empty smoke forecast")], False
    return [], True


def _run_stage2a_cr(app_root, manifest, draws, cfg, pol, post_sum):
    proxy = CleanroomForecastProxy(app_root, forbidden_roots=cfg.forbidden_roots, timeout_s=cfg.timeout_s)
    roll_forb = tuple(dict.fromkeys((*cfg.forbidden_roots, *cfg.rolling_forbidden_roots, str((app_root / "data_collected").resolve()))))
    roll_proxy = CleanroomForecastProxy(app_root, forbidden_roots=roll_forb, timeout_s=cfg.timeout_s)
    hd = _host_data(cfg.obs_train_df, cfg.driver_dfs, cfg.driver_mode, cfg.allowed_realized_drivers)
    empty_p = {"ran": False, "levers": {}}
    try:
        sliced = _slice_host_data(hd, cfg.origin)
        roll_draws, fold_meta = _prep_rolling_draws(app_root, manifest, draws, cfg, post_sum)
    except Exception as exc:
        return None, {}, empty_p, [_fail(FailureCode.SCHEMA_VALIDATION_ERROR, "stage2a:prep", str(exc))], (False, False, False)
    _, r_dict, vr, ran_r = _run_rolling(roll_proxy, manifest, _pick_draws(roll_draws, cfg.max_ppc_draws), sliced, cfg, pol, fold_meta)
    t_rep, vt, ran_t = _run_train_ppc(proxy, manifest, draws, hd, cfg, pol)
    p_sum, vp, ran_p = _run_probes(proxy, manifest, draws, sliced, cfg, pol)
    viols, ran_cr = vr + vt + vp, ran_r or ran_t or ran_p
    if not ran_cr and cfg.obs_train_df is None and cfg.obs_rolling_df is None and not cfg.probe_levers:
        sv, ran_cr = _run_stage2a_smoke(proxy, draws, sliced, cfg)
        viols.extend(sv)
    if ran_cr and (cfg.preview_scenarios or cfg.active_scenario):
        cea_prev, cea_bv = _run_stage2a_cea_preview(proxy, manifest, draws, sliced, cfg)
        if cea_prev is not None:
            p_sum["stage2a_cea_preview"] = cea_prev
        viols.extend(cea_bv)
    return t_rep, r_dict, p_sum, viols, (ran_cr, ran_r, ran_p)


def _invalid_stage2a(code, detail, cfg, pol, manifest_ok):
    viol = _fail(code, "stage2a", detail)
    ist = compute_invariant_states([viol], _CheckFlags(manifest_ok=manifest_ok, holdout_seal_ok=True))
    ev = ExperimentEvidence(
        cfg.claim_ids, cfg.policy_claim_ids, "invalid:unsealed", cfg.is_deep, cfg.self_abstain, invariant_states=ist
    )
    return Stage2aEvalReceipt(
        manifest_ok, "invalid:unsealed", decide(pol, ev, [viol]), (viol,),
        {"all_passed": False, "hypotheses": {}}, {}, {}, {"ran": False, "levers": {}}, ist,
    )


def evaluate_stage2a_bundle(
    app_dir: str | Path,
    config: Stage2aEvalConfig,
    *,
    policy: PolicyThresholds | None = None,
) -> Stage2aEvalReceipt:
    """Validate manifest, audit posteriors, and run cleanroom PPC/rolling/probe checks."""
    pol = policy if policy is not None else PolicyThresholds()
    app_root = Path(app_dir).resolve()
    try:
        manifest = ManifestV2.from_yaml_file(app_root / "output" / "manifest.yaml")
    except SchemaError as exc:
        return _invalid_stage2a(FailureCode.SCHEMA_VALIDATION_ERROR, str(exc), config, pol, False)
    try:
        digest = compute_bundle_digest(app_root)
    except SchemaError as exc:
        return _invalid_stage2a(FailureCode.FROZEN_INTEGRITY_VIOLATION, str(exc), config, pol, True)
    post_v, post_sum = audit_all_posteriors(app_root, manifest, pol, config.is_deep)
    viols, t_rep, r_dict, p_sum = list(post_v), None, {}, {"ran": False, "levers": {}}
    ran_cr, ran_r, ran_p = False, False, False
    try:
        draws = load_ensemble_draws(app_root, manifest, max(config.max_ppc_draws, 8))
    except Exception as exc:
        draws = pd.DataFrame()
        viols.append(_fail(FailureCode.SCHEMA_VALIDATION_ERROR, "posterior:draws", f"draw load failed: {exc}"))
    if not draws.empty:
        t_rep, r_dict, p_sum, cr_v, (ran_cr, ran_r, ran_p) = _run_stage2a_cr(app_root, manifest, draws, config, pol, post_sum)
        viols.extend(cr_v)
    req_inv, has_custom = _req_codes(manifest)
    probes_req = bool(config.policy_claim_ids or config.probe_levers)
    flags = _CheckFlags(True, True, True, ran_cr, t_rep is not None, ran_r, ran_p, probes_req, True, has_custom)
    ist = compute_invariant_states(viols, flags, req_inv)
    ev = ExperimentEvidence(
        config.claim_ids, config.policy_claim_ids, digest, config.is_deep, config.self_abstain,
        required_invariants=req_inv, invariant_states=ist,
    )
    return Stage2aEvalReceipt(
        True, digest, decide(pol, ev, viols), tuple(viols), post_sum,
        t_rep.to_dict() if t_rep is not None else {}, r_dict, p_sum, ist,
    )


# ---------------------------------------------------------------------------
# Transactional Single-Look Sealed Holdout & Scenario Runner
# ---------------------------------------------------------------------------


def _invalid_holdout(code, detail, cfg, pol, digest="invalid:holdout", looks=0):
    viol = _fail(code, "holdout", detail)
    ev = ExperimentEvidence(
        cfg.claim_ids, cfg.policy_claim_ids, digest, cfg.is_deep,
        invariant_states=compute_invariant_states([viol], _CheckFlags()),
        has_cross_family_review=cfg.has_cross_family_review, claim_tier_caps=cfg.claim_tier_caps,
    )
    return HostEvalReceipt(
        digest, False, looks, {}, "", {}, decide(pol, ev, [viol], cfg.review_ledger), (viol,),
        policy_information_cutoff=cfg.policy_information_cutoff,
    )


def _make_holdout_proxy(ctx: _HoldoutCtx):
    extra_forb = [str(ctx.vault_root), str(ctx.ledger_file.resolve())]
    if ctx.cfg.holdout_csv_path is not None:
        extra_forb.append(str(Path(ctx.cfg.holdout_csv_path).resolve()))
    forb = tuple(dict.fromkeys((*ctx.cfg.forbidden_roots, *extra_forb)))
    return CleanroomForecastProxy(ctx.app_root, forbidden_roots=forb, timeout_s=ctx.cfg.timeout_s)


def _score_holdout_obs(ctx: _HoldoutCtx, scen_df: pd.DataFrame, obs_h: pd.DataFrame | None, sliced: HostData):
    if obs_h is None:
        return None, []
    base_df = scen_df[scen_df["scenario"] == ctx.cfg.baseline_scenario] if "scenario" in scen_df.columns else scen_df
    t_cols = resolve_obs_target_cols(ctx.manifest, obs_h, ctx.cfg.scored_targets)
    orig_obs = sliced.observations if ctx.cfg.obs_train_df is not None else None
    rep = score_predictions(
        base_df, obs_h, split="holdout", target_cols=t_cols, policy=ctx.pol, origin_obs_df=orig_obs, origin=ctx.cfg.origin
    )
    return rep, list(rep.violations)


def _run_holdout_cr(ctx: _HoldoutCtx):
    viols, _ = audit_all_posteriors(ctx.app_root, ctx.manifest, ctx.pol, ctx.cfg.is_deep)
    obs_h, v_dig = load_sealed_snapshot(
        ctx.vault_root, obs_holdout_df=ctx.cfg.obs_holdout_df, holdout_csv_path=ctx.cfg.holdout_csv_path
    )
    if obs_h is None:
        viols.append(_fail(FailureCode.INCOMPLETE_PRE_UNLOCK_SEAL, "sealed_holdout", "missing sealed holdout data"))
    try:
        draws = load_ensemble_draws(ctx.app_root, ctx.manifest, ctx.cfg.max_eval_draws)
        hd = _host_data(ctx.cfg.obs_train_df, ctx.cfg.driver_dfs, ctx.cfg.driver_mode, ctx.cfg.allowed_realized_drivers)
        sliced = _slice_host_data(hd, ctx.cfg.origin)
    except Exception as exc:
        return None, None, {}, viols + [_fail(FailureCode.SCHEMA_VALIDATION_ERROR, "holdout:prep", str(exc))], False, v_dig
    scens = tuple(dict.fromkeys((ctx.cfg.baseline_scenario, *ctx.cfg.scenarios)))
    try:
        scen_df = _make_holdout_proxy(ctx).forecast_batch(
            draws, sliced, origin=ctx.cfg.origin, horizon=int(ctx.cfg.horizon), scenarios=scens, seeds=(0,)
        )
    except CleanroomError as exc:
        return None, None, {}, viols + [_fail(exc.failure_code, "holdout:cleanroom", str(exc))], False, v_dig
    except Exception as exc:
        return None, None, {}, viols + [_fail(FailureCode.CLEANROOM_REPLAY_MISMATCH, "holdout:cleanroom", str(exc))], False, v_dig
    h_rep, hv = _score_holdout_obs(ctx, scen_df, obs_h, sliced)
    s_df, cea, sv = summarize_scenarios(
        scen_df, ctx.manifest, baseline_scenario=ctx.cfg.baseline_scenario,
        discount_rate=ctx.cfg.discount_rate, periods_per_year=ctx.cfg.periods_per_year,
        expected_scenarios=scens, origin=ctx.cfg.origin,
    )
    return h_rep, s_df, cea, viols + hv + sv, True, v_dig


def _write_receipt_final(
    app_root: Path, draft: HostEvalReceipt, scen_df: pd.DataFrame | None, *, preserve_receipt: bool = False
) -> HostEvalReceipt:
    scen_path, final_sha = write_holdout_outputs(app_root, draft, scen_df, preserve_receipt=preserve_receipt)
    return HostEvalReceipt(
        draft.committed_digest, draft.cached_receipt, draft.holdout_looks, draft.holdout_report,
        scen_path, draft.cea_summary, draft.decision, draft.violations, draft.scenarios_rows,
        final_sha, draft.policy_information_cutoff,
    )


def _recompute_cached(
    ctx: _HoldoutCtx, facts: Mapping[str, Any], ledger: Mapping[str, Any], *, legacy_replay: bool = False
) -> HostEvalReceipt:
    base_v = list(deserialize_violations(facts.get("violations", ())))
    if legacy_replay:
        base_v.extend(legacy_holdout_cap_viols(facts, ctx.pol))
    base_ist = deserialize_invariant_states(facts.get("invariant_states", {}))
    stored_v, ist = merge_stage2a_into(base_v, base_ist, ctx.cfg.stage2a_receipt)
    breached = bool(ledger.get("breach"))
    if breached:
        reasons = "; ".join(str(r) for r in ledger.get("breach_reasons", ("prior breach",)))
        stored_v.append(_fail(FailureCode.HOLDOUT_EXPOSURE_BREACH, "sealed_holdout:sticky_breach", reasons))
        ist[FailureCode.HOLDOUT_EXPOSURE_BREACH] = CheckState.FAIL
    req_inv, _ = _req_codes(ctx.manifest)
    ev = ExperimentEvidence(
        ctx.cfg.claim_ids, ctx.cfg.policy_claim_ids, ctx.digest, ctx.cfg.is_deep,
        required_invariants=req_inv, invariant_states=ist,
        has_cross_family_review=ctx.cfg.has_cross_family_review, claim_tier_caps=ctx.cfg.claim_tier_caps,
    )
    dec = decide(ctx.pol, ev, stored_v, review_ledger=ctx.cfg.review_ledger)
    rows = tuple(dict(r) for r in facts.get("scenarios_rows", ()))
    scen_df = pd.DataFrame(rows, columns=list(facts.get("scenarios_cols", ())) or None) if (rows and not breached) else None
    cutoff = facts.get("policy_information_cutoff", ctx.cfg.policy_information_cutoff)
    draft = HostEvalReceipt(
        ctx.digest, True, int(ledger.get("holdout_looks", 1)), dict(facts.get("holdout_report", {})),
        str(facts.get("scenarios_csv_path", "")), dict(facts.get("cea_summary", {})),
        dec, tuple(stored_v), rows, str(facts.get("scenarios_sha256", "")), cutoff,
    )
    return _write_receipt_final(ctx.app_root, draft, scen_df, preserve_receipt=breached)


def _tampered_holdout(ctx: _HoldoutCtx, ledger: dict[str, Any], reason: str) -> HostEvalReceipt:
    looks, _ = record_tamper_breach(ctx.ledger_file, ledger, digest=ctx.digest, reason=reason)
    viols = [
        _fail(FailureCode.HOLDOUT_EXPOSURE_BREACH, "sealed_holdout:digest_change", reason, float(looks), 1.0),
        _fail(FailureCode.FROZEN_INTEGRITY_VIOLATION, "sealed_holdout:tamper", reason),
    ]
    ev = ExperimentEvidence(
        ctx.cfg.claim_ids, ctx.cfg.policy_claim_ids, ctx.digest, ctx.cfg.is_deep,
        invariant_states=compute_invariant_states(viols, _CheckFlags(manifest_ok=True)),
        has_cross_family_review=ctx.cfg.has_cross_family_review, claim_tier_caps=ctx.cfg.claim_tier_caps,
    )
    receipt = HostEvalReceipt(
        ctx.digest, False, looks, {}, "", {}, decide(ctx.pol, ev, viols, ctx.cfg.review_ledger), tuple(viols),
        policy_information_cutoff=ctx.cfg.policy_information_cutoff,
    )
    write_holdout_outputs(ctx.app_root, receipt, None, preserve_receipt=True)
    return receipt


def _build_holdout_facts(h_rep, cea, scen_info, merged_v, ist, cutoff) -> dict[str, Any]:
    return build_holdout_facts_dict(
        h_rep, cea, scen_info, serialize_violations(merged_v), serialize_invariant_states(ist), cutoff
    )


def _commit_scored_look(ctx: _HoldoutCtx, ledger: dict[str, Any], scored: tuple[Any, ...], dec: Any, merged_v, ist) -> HostEvalReceipt:
    h_rep, scen_df, cea, v_dig = scored
    final_fp = compute_eval_fingerprint({"cfg_fp": ctx.eval_fp}, v_dig)
    has_scen = scen_df is not None and not scen_df.empty
    scen_rows = tuple(scen_df.to_dict(orient="records")) if has_scen else ()
    scen_cols = tuple(str(c) for c in scen_df.columns) if has_scen else ()
    scen_sha = hash_bytes(scen_df.to_csv(index=False).encode("utf-8")) if has_scen else ""
    out_csv = str(ctx.app_root / "output" / "scenarios.csv") if has_scen else ""
    cutoff = ctx.cfg.policy_information_cutoff
    facts = _build_holdout_facts(h_rep, cea, (out_csv, scen_rows, scen_sha, scen_cols), merged_v, ist, cutoff)
    commit_holdout_facts(ctx.ledger_file, ledger, digest=ctx.digest, eval_fingerprint=final_fp, facts=facts)
    draft = HostEvalReceipt(
        ctx.digest, False, 1, facts["holdout_report"], out_csv, cea, dec, tuple(merged_v), scen_rows, scen_sha, cutoff
    )
    return _write_receipt_final(ctx.app_root, draft, scen_df)


def _execute_first_look(ctx: _HoldoutCtx, ledger: dict[str, Any]) -> HostEvalReceipt:
    reserve_holdout_look(ctx.ledger_file, ledger, digest=ctx.digest, eval_fingerprint=ctx.eval_fp)
    h_rep, scen_df, cea, viols, ran_cr, v_dig = _run_holdout_cr(ctx)
    req_inv, has_custom = _req_codes(ctx.manifest)
    flags = _CheckFlags(True, True, True, ran_cr, holdout_seal_ok=h_rep is not None, unsupported_invariants=has_custom)
    merged_v, ist = merge_stage2a_into(viols, compute_invariant_states(viols, flags, req_inv), ctx.cfg.stage2a_receipt)
    ev = ExperimentEvidence(
        ctx.cfg.claim_ids, ctx.cfg.policy_claim_ids, ctx.digest, ctx.cfg.is_deep,
        required_invariants=req_inv, invariant_states=ist,
        has_cross_family_review=ctx.cfg.has_cross_family_review, claim_tier_caps=ctx.cfg.claim_tier_caps,
    )
    dec = decide(ctx.pol, ev, merged_v, review_ledger=ctx.cfg.review_ledger)
    if not ran_cr and h_rep is None and not any(v.code == FailureCode.HOLDOUT_EXPOSURE_BREACH for v in viols):
        reason = "; ".join(v.detail for v in viols[:3]) or "cleanroom failed before holdout scoring"
        release_unscored_holdout_look(ctx.ledger_file, ledger, digest=ctx.digest, reason=reason)
        return HostEvalReceipt(
            ctx.digest, False, int(ledger.get("holdout_looks", 0)), {}, "", {},
            dec, tuple(merged_v), (), "", ctx.cfg.policy_information_cutoff,
        )
    return _commit_scored_look(ctx, ledger, (h_rep, scen_df, cea, v_dig), dec, merged_v, ist)


def _replay_committed(ctx: _HoldoutCtx, facts: Mapping[str, Any], ledger: dict[str, Any]) -> HostEvalReceipt:
    v_dig = vault_data_digest(
        ctx.vault_root, obs_holdout_df=ctx.cfg.obs_holdout_df, holdout_csv_path=ctx.cfg.holdout_csv_path
    )
    stored_fp = facts.get("eval_fingerprint")
    if stored_fp == compute_eval_fingerprint({"cfg_fp": ctx.eval_fp}, v_dig):
        return _recompute_cached(ctx, facts, ledger)
    leg_cfg = compute_holdout_cfg_fingerprint(ctx.cfg, ctx.pol, legacy_defaults=True)
    if leg_cfg is not None and stored_fp == compute_eval_fingerprint({"cfg_fp": leg_cfg}, v_dig):
        return _recompute_cached(ctx, facts, ledger, legacy_replay=True)
    return _tampered_holdout(ctx, ledger, "eval config/vault changed on replay")


def evaluate_sealed_holdout_and_scenarios(
    app_dir: str | Path,
    vault_dir: str | Path,
    ledger_path: str | Path,
    config: HoldoutEvalConfig,
    *,
    policy: PolicyThresholds | None = None,
) -> HostEvalReceipt:
    """Evaluate frozen bundle once against physically isolated sealed holdout under an advisory lock."""
    pol = policy if policy is not None else PolicyThresholds()
    app_root, vault_root, ledger_file = Path(app_dir).resolve(), Path(vault_dir).resolve(), Path(ledger_path)
    if not is_vault_isolated(app_root, vault_root, config.holdout_csv_path):
        return _invalid_holdout(FailureCode.HOLDOUT_EXPOSURE_BREACH, "vault_dir overlaps app_dir", config, pol)
    try:
        manifest = ManifestV2.from_yaml_file(app_root / "output" / "manifest.yaml")
        digest = compute_bundle_digest(app_root)
    except SchemaError as exc:
        return _invalid_holdout(FailureCode.SCHEMA_VALIDATION_ERROR, str(exc), config, pol)
    ctx = _HoldoutCtx(app_root, vault_root, ledger_file, manifest, digest, compute_holdout_cfg_fingerprint(config, pol) or "", config, pol)
    with ledger_lock(ledger_file):
        try:
            ledger = load_ledger_strict(ledger_file)
        except LedgerCorruptError as exc:
            return _invalid_holdout(FailureCode.HOLDOUT_EXPOSURE_BREACH, str(exc), config, pol, digest=digest)
        mismatch = _digest_mismatch_reason(digest, config)
        if mismatch is not None:
            return _tampered_holdout(ctx, ledger, mismatch) if int(ledger.get("holdout_looks", 0)) >= 1 else _invalid_holdout(
                FailureCode.FROZEN_INTEGRITY_VIOLATION, mismatch, config, pol, digest=digest
            )
        facts_map = dict(ledger.get("facts", {}))
        if digest in facts_map and ledger.get("status") == "committed":
            return _replay_committed(ctx, facts_map[digest], ledger)
        if ledger.get("status") == "in_progress":
            return _tampered_holdout(ctx, ledger, "interrupted prior holdout look")
        if int(ledger.get("holdout_looks", 0)) >= 1:
            return _tampered_holdout(ctx, ledger, f"refusing digest {digest} != {ledger.get('first_digest')}")
        return _execute_first_look(ctx, ledger)


# ---------------------------------------------------------------------------
# Preflight CLI Entrypoint (`python -m v3.host_runner preflight <app_dir>`)
# ---------------------------------------------------------------------------


def _preflight_probes_adapter(app_root, manifest, draws, pol, opts):
    cfg = Stage2aEvalConfig(
        origin=opts["origin"], horizon=int(opts["horizon"]), baseline_scenario=opts.get("baseline") or "baseline",
        active_scenario=opts["active"], probe_levers=tuple((lid, None) for lid in manifest.contract_levers),
        timeout_s=int(opts["timeout_s"]),
    )
    proxy = CleanroomForecastProxy(app_root, timeout_s=cfg.timeout_s)
    p_sum, pv, _ = _run_probes(proxy, manifest, draws, _host_data(None, {}, "frozen_at_origin", None), cfg, pol)
    return p_sum, pv


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint supporting `python -m v3.host_runner preflight <app_dir>`."""
    args, p_opts = parse_host_runner_argv(argv)
    if args.command == "preflight":
        result, rc = run_preflight(
            Path(args.app_dir), smoke=bool(args.smoke), is_deep=not bool(args.standard),
            timeout_s=int(args.timeout), probe_opts=p_opts, probes_fn=_preflight_probes_adapter,
        )
        print(json.dumps(result, indent=2, sort_keys=True))
        return rc
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
