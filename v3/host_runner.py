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
from v3.host_data import HostData, parse_period_key
from v3.host_ledger import (
    LedgerCorruptError,
    commit_holdout_facts,
    compute_eval_fingerprint,
    deserialize_invariant_states,
    deserialize_violations,
    hash_bytes,
    is_vault_isolated,
    ledger_lock,
    load_ledger_strict,
    load_sealed_snapshot,
    record_tamper_breach,
    reserve_holdout_look,
    serialize_invariant_states,
    serialize_violations,
    vault_data_digest,
    write_holdout_outputs,
)
from v3.host_scoring import (
    PPCReplayConfig,
    before_period,
    check_training_ppc_replay,
    infer_pre_period,
    period_span,
    score_predictions,
    summarize_scenarios,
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

_KEY_COLS = frozenset({"period", "stratum", "scenario", "draw_id", "seed"})
_PROBE_CODES = (
    FailureCode.CONSERVATION_VIOLATION,
    FailureCode.TIMESTEP_CONVERGENCE_FAIL,
    FailureCode.SEED_DETERMINISM_OR_VARIATION_FAIL,
    FailureCode.ZERO_COVERAGE_INVARIANCE_FAIL,
    FailureCode.ZERO_EFFICACY_INVARIANCE_FAIL,
    FailureCode.PRICE_SCALING_INVARIANCE_FAIL,
    FailureCode.TREATED_BILLED_MISMATCH,
)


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
    timeout_s: int = 120
    max_ppc_draws: int = 32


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

    def to_dict(self) -> dict[str, Any]:
        """Serialize host holdout receipt into a JSON-safe dictionary."""
        return {
            "committed_digest": self.committed_digest, "cached_receipt": bool(self.cached_receipt),
            "holdout_looks": int(self.holdout_looks), "holdout_report": self.holdout_report,
            "scenarios_csv_path": self.scenarios_csv_path, "cea_summary": self.cea_summary,
            "decision": decision_to_dict(self.decision), "violations": [viol_to_dict(v) for v in self.violations],
            "scenarios_sha256": self.scenarios_sha256,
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


def _inv_states(violations, f, required=()):
    failed = {v.code for v in violations if v.state == CheckState.FAIL}
    unver = {v.code for v in violations if v.state == CheckState.UNVERIFIED}
    req_set = set(required)
    sealed = f.manifest_ok and f.digest_ok and f.posterior_audited and f.cleanroom_ran and f.holdout_seal_ok
    rows = (
        (FailureCode.SCHEMA_VALIDATION_ERROR, f.manifest_ok, False),
        (FailureCode.FROZEN_INTEGRITY_VIOLATION, f.digest_ok, False),
        (FailureCode.PERMUTED_OR_SHUFFLED_DRAWS, f.posterior_audited, False),
        (FailureCode.CLEANROOM_REPLAY_MISMATCH, f.cleanroom_ran, False),
        (FailureCode.HOLDOUT_EXPOSURE_BREACH, f.cleanroom_ran and f.holdout_seal_ok, False),
        (FailureCode.INCOMPLETE_PRE_UNLOCK_SEAL, sealed, False),
        (FailureCode.POSTERIOR_RHAT_FAIL, f.posterior_audited, True),
        (FailureCode.POSTERIOR_ESS_FAIL, f.posterior_audited, True),
        (FailureCode.PARAMETER_ORDER_OR_BOUND_FAIL, f.posterior_audited, True),
        (FailureCode.TRAIN_FIT_FAIL, f.train_ran, True),
        (FailureCode.ROLLING_FIT_FAIL, f.rolling_ran, True),
        *((c, f.probes_ran, not f.probes_required) for c in _PROBE_CODES),
    )
    out: dict[FailureCode, CheckState] = {}
    for code, ran, opt in rows:
        is_opt = opt and (code not in req_set)
        if code in failed:
            out[code] = CheckState.FAIL
        elif code in unver:
            out[code] = CheckState.UNVERIFIED
        else:
            out[code] = CheckState.PASS if ran else (CheckState.NOT_APPLICABLE if is_opt else CheckState.UNVERIFIED)
    if f.unsupported_invariants:
        out[FailureCode.UNVERIFIED_REQUIRED_INVARIANT] = CheckState.UNVERIFIED
    return out


def _obs_cols(manifest, obs_df, scored_targets=()):
    if scored_targets:
        return list(scored_targets)
    obs_data_cols = [c for c in obs_df.columns if c not in _KEY_COLS]
    return obs_data_cols or [t.target_id for t in manifest.targets if t.target_id in obs_df.columns]


def _pick_draws(draws, max_n):
    if len(draws) <= max_n:
        return draws.reset_index(drop=True)
    return draws.iloc[np.linspace(0, len(draws) - 1, max(1, int(max_n)), dtype=int)].reset_index(drop=True)


# ---------------------------------------------------------------------------
# Stage-2a Bundle Evaluation
# ---------------------------------------------------------------------------


def _run_rolling(proxy, manifest, sub_draws, sliced, cfg, pol):
    if cfg.obs_rolling_df is None:
        return None, None, [], False
    try:
        pred = proxy.forecast_batch(
            sub_draws, sliced, origin=cfg.origin, horizon=int(cfg.horizon),
            scenarios=(cfg.baseline_scenario,), seeds=(0,), overrides=None,
        )
    except CleanroomError as exc:
        return None, None, [_fail(exc.failure_code, "rolling:cleanroom", str(exc))], False
    if "scenario" in pred.columns:
        pred = pred.loc[pred["scenario"] == cfg.baseline_scenario].copy()
    t_cols = _obs_cols(manifest, cfg.obs_rolling_df, cfg.scored_targets)
    rep = score_predictions(pred, cfg.obs_rolling_df, split="rolling", target_cols=t_cols, policy=pol)
    return pred, rep, list(rep.violations), True


def _run_train_ppc(proxy, manifest, draws, hd, roll_pred, cfg, pol):
    if cfg.obs_train_df is None:
        return None, [], False
    obs_p = set(cfg.obs_train_df["period"].tolist())
    t_cols = _obs_cols(manifest, cfg.obs_train_df, cfg.scored_targets)
    if roll_pred is not None and not roll_pred.empty and obs_p.issubset(set(roll_pred["period"].tolist())):
        rep = score_predictions(roll_pred, cfg.obs_train_df, split="train", target_cols=t_cols, policy=pol)
        return rep, list(rep.violations), True
    min_p = min(obs_p, key=parse_period_key)
    use_cfg = before_period(cfg.origin, min_p)
    ppc_origin = cfg.origin if use_cfg else infer_pre_period(list(obs_p))
    ppc_horizon = cfg.horizon if use_cfg else period_span(obs_p)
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
    for lid, ucost in cfg.probe_levers:
        pcfg = ProbeConfig(cfg.origin, int(cfg.horizon), cfg.baseline_scenario, cfg.active_scenario, lid, ucost)
        try:
            lv = run_perturbation_probes(proxy, manifest, p_draws, sliced, pcfg, pol)
            ran_any = True
        except CleanroomError as exc:
            lv = [_fail(exc.failure_code, f"probe:{lid}", str(exc))]
        lever_res[lid] = {"passed": len(lv) == 0, "n_violations": len(lv)}
        viols.extend(lv)
    return {"ran": True, "levers": lever_res}, viols, ran_any


def _run_stage2a_cr(app_root, manifest, draws, cfg, pol):
    proxy = CleanroomForecastProxy(app_root, forbidden_roots=cfg.forbidden_roots, timeout_s=cfg.timeout_s)
    hd = _host_data(cfg.obs_train_df, cfg.driver_dfs, cfg.driver_mode, cfg.allowed_realized_drivers)
    empty_p = {"ran": False, "levers": {}}
    try:
        sliced = _slice_host_data(hd, cfg.origin)
        roll_draws = load_ensemble_draws(app_root, manifest, cfg.max_ppc_draws, fold_key=cfg.fold_key) if cfg.fold_key else draws
    except Exception as exc:
        return None, None, empty_p, [_fail(FailureCode.SCHEMA_VALIDATION_ERROR, "stage2a:prep", str(exc))], False, False
    r_pred, r_rep, vr, ran_r = _run_rolling(proxy, manifest, _pick_draws(roll_draws, cfg.max_ppc_draws), sliced, cfg, pol)
    t_rep, vt, ran_t = _run_train_ppc(proxy, manifest, draws, hd, r_pred, cfg, pol)
    p_sum, vp, ran_p = _run_probes(proxy, manifest, draws, sliced, cfg, pol)
    viols, ran_cr = vr + vt + vp, ran_r or ran_t or ran_p
    if not ran_cr and cfg.obs_train_df is None and cfg.obs_rolling_df is None and not cfg.probe_levers:
        try:
            smoke_df = proxy.forecast_batch(
                draws.iloc[:1].reset_index(drop=True), sliced, origin=cfg.origin,
                horizon=int(cfg.horizon), scenarios=(cfg.baseline_scenario,), seeds=(0,), overrides=None,
            )
            if smoke_df.empty:
                viols.append(_fail(FailureCode.SCHEMA_VALIDATION_ERROR, "stage2a:smoke", "empty smoke forecast"))
            else:
                ran_cr = True
        except CleanroomError as exc:
            viols.append(_fail(exc.failure_code, "stage2a:smoke", str(exc)))
    return t_rep, r_rep, p_sum, viols, ran_cr, ran_p


def _invalid_stage2a(code, detail, cfg, pol, manifest_ok):
    viol = _fail(code, "stage2a", detail)
    ist = _inv_states([viol], _CheckFlags(manifest_ok=manifest_ok, holdout_seal_ok=True))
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
    viols, t_rep, r_rep, p_sum, ran_cr, ran_p = list(post_v), None, None, {"ran": False, "levers": {}}, False, False
    try:
        draws = load_ensemble_draws(app_root, manifest, max(config.max_ppc_draws, 8))
    except Exception as exc:
        draws = pd.DataFrame()
        viols.append(_fail(FailureCode.SCHEMA_VALIDATION_ERROR, "posterior:draws", f"draw load failed: {exc}"))
    if not draws.empty:
        t_rep, r_rep, p_sum, cr_v, ran_cr, ran_p = _run_stage2a_cr(app_root, manifest, draws, config, pol)
        viols.extend(cr_v)
    req_inv, has_custom = _req_codes(manifest)
    probes_req = bool(config.policy_claim_ids or config.probe_levers)
    flags = _CheckFlags(True, True, True, ran_cr, t_rep is not None, r_rep is not None, ran_p, probes_req, True, has_custom)
    ist = _inv_states(viols, flags, req_inv)
    ev = ExperimentEvidence(
        config.claim_ids, config.policy_claim_ids, digest, config.is_deep, config.self_abstain,
        required_invariants=req_inv, invariant_states=ist,
    )
    return Stage2aEvalReceipt(
        True, digest, decide(pol, ev, viols), tuple(viols), post_sum,
        t_rep.to_dict() if t_rep is not None else {}, r_rep.to_dict() if r_rep is not None else {}, p_sum, ist,
    )


# ---------------------------------------------------------------------------
# Transactional Single-Look Sealed Holdout & Scenario Runner
# ---------------------------------------------------------------------------


def _invalid_holdout(code, detail, cfg, pol, digest="invalid:holdout", looks=0):
    viol = _fail(code, "holdout", detail)
    ev = ExperimentEvidence(
        cfg.claim_ids, cfg.policy_claim_ids, digest, cfg.is_deep,
        invariant_states=_inv_states([viol], _CheckFlags()),
        has_cross_family_review=cfg.has_cross_family_review, claim_tier_caps=cfg.claim_tier_caps,
    )
    return HostEvalReceipt(digest, False, looks, {}, "", {}, decide(pol, ev, [viol], cfg.review_ledger), (viol,))


def _merge_s2a_into(viols, ist, s2a):
    """Merge Stage-2a violations, decision blockers (incl. self_abstain), and invariant states."""
    if s2a is None:
        return list(viols), dict(ist)
    merged_v, out_ist = list(viols), dict(ist)
    seen = {(v.code, v.subject, v.detail) for v in merged_v}
    extra_v = tuple(s2a.violations) + tuple(s2a.decision.blocking_violations) + tuple(s2a.decision.restricting_violations)
    for v in extra_v:
        if (v.code, v.subject, v.detail) not in seen:
            merged_v.append(v)
            seen.add((v.code, v.subject, v.detail))
    for code, state in s2a.invariant_states.items():
        if state == CheckState.FAIL:
            out_ist[code] = CheckState.FAIL
        elif state == CheckState.UNVERIFIED and out_ist.get(code) != CheckState.FAIL:
            out_ist[code] = CheckState.UNVERIFIED
        elif state == CheckState.PASS and out_ist.get(code) == CheckState.NOT_APPLICABLE:
            out_ist[code] = CheckState.PASS
    for v in merged_v:
        if v.state == CheckState.FAIL:
            out_ist[v.code] = CheckState.FAIL
    return merged_v, out_ist


def _make_holdout_proxy(ctx: _HoldoutCtx):
    extra_forb = [str(ctx.vault_root), str(ctx.ledger_file.resolve())]
    if ctx.cfg.holdout_csv_path is not None:
        extra_forb.append(str(Path(ctx.cfg.holdout_csv_path).resolve()))
    forb = tuple(dict.fromkeys((*ctx.cfg.forbidden_roots, *extra_forb)))
    return CleanroomForecastProxy(ctx.app_root, forbidden_roots=forb, timeout_s=ctx.cfg.timeout_s)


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
    h_rep = None
    if obs_h is not None:
        base_df = scen_df.loc[scen_df["scenario"] == ctx.cfg.baseline_scenario].copy() if "scenario" in scen_df.columns else scen_df
        t_cols = _obs_cols(ctx.manifest, obs_h, ctx.cfg.scored_targets)
        h_rep = score_predictions(base_df, obs_h, split="holdout", target_cols=t_cols, policy=ctx.pol)
        viols.extend(h_rep.violations)
    s_df, cea, sv = summarize_scenarios(
        scen_df, ctx.manifest, baseline_scenario=ctx.cfg.baseline_scenario,
        discount_rate=ctx.cfg.discount_rate, periods_per_year=ctx.cfg.periods_per_year, expected_scenarios=scens,
    )
    return h_rep, s_df, cea, viols + sv, True, v_dig


def _recompute_cached(ctx: _HoldoutCtx, facts: Mapping[str, Any], ledger: Mapping[str, Any]) -> HostEvalReceipt:
    base_v = list(deserialize_violations(facts.get("violations", ())))
    base_ist = deserialize_invariant_states(facts.get("invariant_states", {}))
    stored_v, ist = _merge_s2a_into(base_v, base_ist, ctx.cfg.stage2a_receipt)
    if ledger.get("breach"):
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
    scen_df = pd.DataFrame(rows) if rows else None
    receipt = HostEvalReceipt(
        ctx.digest, True, int(ledger.get("holdout_looks", 1)), dict(facts.get("holdout_report", {})),
        str(facts.get("scenarios_csv_path", "")), dict(facts.get("cea_summary", {})),
        dec, tuple(stored_v), rows, str(facts.get("scenarios_sha256", "")),
    )
    write_holdout_outputs(ctx.app_root, receipt, scen_df)
    return receipt


def _tampered_holdout(ctx: _HoldoutCtx, ledger: dict[str, Any], reason: str) -> HostEvalReceipt:
    looks, _ = record_tamper_breach(ctx.ledger_file, ledger, digest=ctx.digest, reason=reason)
    viols = [
        _fail(FailureCode.HOLDOUT_EXPOSURE_BREACH, "sealed_holdout:digest_change", reason, float(looks), 1.0),
        _fail(FailureCode.FROZEN_INTEGRITY_VIOLATION, "sealed_holdout:tamper", reason),
    ]
    ev = ExperimentEvidence(
        ctx.cfg.claim_ids, ctx.cfg.policy_claim_ids, ctx.digest, ctx.cfg.is_deep,
        invariant_states=_inv_states(viols, _CheckFlags(manifest_ok=True)),
        has_cross_family_review=ctx.cfg.has_cross_family_review, claim_tier_caps=ctx.cfg.claim_tier_caps,
    )
    receipt = HostEvalReceipt(
        ctx.digest, False, looks, {}, "", {}, decide(ctx.pol, ev, viols, ctx.cfg.review_ledger), tuple(viols)
    )
    write_holdout_outputs(ctx.app_root, receipt, None)
    return receipt


def _execute_first_look(ctx: _HoldoutCtx, ledger: dict[str, Any]) -> HostEvalReceipt:
    reserve_holdout_look(ctx.ledger_file, ledger, digest=ctx.digest, eval_fingerprint=ctx.eval_fp)
    h_rep, scen_df, cea, viols, ran_cr, v_dig = _run_holdout_cr(ctx)
    final_fp = compute_eval_fingerprint({"cfg_fp": ctx.eval_fp}, v_dig)
    req_inv, has_custom = _req_codes(ctx.manifest)
    flags = _CheckFlags(True, True, True, ran_cr, holdout_seal_ok=h_rep is not None, unsupported_invariants=has_custom)
    merged_v, ist = _merge_s2a_into(viols, _inv_states(viols, flags, req_inv), ctx.cfg.stage2a_receipt)
    ev = ExperimentEvidence(
        ctx.cfg.claim_ids, ctx.cfg.policy_claim_ids, ctx.digest, ctx.cfg.is_deep,
        required_invariants=req_inv, invariant_states=ist,
        has_cross_family_review=ctx.cfg.has_cross_family_review, claim_tier_caps=ctx.cfg.claim_tier_caps,
    )
    dec = decide(ctx.pol, ev, merged_v, review_ledger=ctx.cfg.review_ledger)
    has_scen = scen_df is not None and not scen_df.empty
    scen_rows = tuple(scen_df.to_dict(orient="records")) if has_scen else ()
    scen_sha = hash_bytes(scen_df.to_csv(index=False).encode("utf-8")) if has_scen else ""
    out_csv = str(ctx.app_root / "output" / "scenarios.csv") if has_scen else ""
    facts = {
        "holdout_report": h_rep.to_dict() if h_rep is not None else {}, "cea_summary": cea,
        "scenarios_csv_path": out_csv, "scenarios_rows": list(scen_rows), "scenarios_sha256": scen_sha,
        "violations": serialize_violations(merged_v), "invariant_states": serialize_invariant_states(ist),
    }
    commit_holdout_facts(ctx.ledger_file, ledger, digest=ctx.digest, eval_fingerprint=final_fp, facts=facts)
    draft = HostEvalReceipt(ctx.digest, False, 1, facts["holdout_report"], out_csv, cea, dec, tuple(merged_v), scen_rows, scen_sha)
    scen_path, final_sha = write_holdout_outputs(ctx.app_root, draft, scen_df)
    return HostEvalReceipt(ctx.digest, False, 1, facts["holdout_report"], scen_path, cea, dec, tuple(merged_v), scen_rows, final_sha)


def _cfg_fp_for(cfg: HoldoutEvalConfig, pol: PolicyThresholds) -> str:
    scens = tuple(dict.fromkeys((cfg.baseline_scenario, *cfg.scenarios)))
    train_dig = hash_bytes(cfg.obs_train_df.to_csv(index=False).encode("utf-8")) if cfg.obs_train_df is not None else "none"
    drv_dig = {k: hash_bytes(v.to_csv(index=False).encode("utf-8")) for k, v in sorted(cfg.driver_dfs.items())}
    spec_map = {
        "origin": repr(cfg.origin), "horizon": repr(cfg.horizon), "scenarios": list(scens),
        "baseline_scenario": cfg.baseline_scenario, "is_deep": bool(cfg.is_deep),
        "driver_mode": cfg.driver_mode, "allowed_drv": sorted(cfg.allowed_realized_drivers) if cfg.allowed_realized_drivers else None,
        "train_dig": train_dig, "drv_dig": drv_dig, "max_eval_draws": int(cfg.max_eval_draws),
        "discount_rate": float(cfg.discount_rate), "periods_per_year": float(cfg.periods_per_year),
        "scored_targets": list(cfg.scored_targets), "rhat_max": pol.rhat_max,
        "ess_min": pol.ess_min_deep if cfg.is_deep else pol.ess_min_standard,
    }
    return compute_eval_fingerprint(spec_map, "cfg_only")


def _digest_mismatch_reason(digest: str, cfg: HoldoutEvalConfig) -> str | None:
    if cfg.expected_digest is not None and digest != cfg.expected_digest:
        return f"digest {digest} != expected_digest {cfg.expected_digest}"
    if cfg.stage2a_receipt is not None and digest != cfg.stage2a_receipt.committed_digest:
        return f"digest {digest} != stage2a_receipt.committed_digest {cfg.stage2a_receipt.committed_digest}"
    if cfg.stage2a_receipt is not None and not cfg.stage2a_receipt.decision.stage2a_unlock_allowed:
        return "stage2a_receipt did not allow Stage-2b unlock"
    return None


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
    cfg_fp = _cfg_fp_for(config, pol)
    ctx = _HoldoutCtx(app_root, vault_root, ledger_file, manifest, digest, cfg_fp, config, pol)
    with ledger_lock(ledger_file):
        try:
            ledger = load_ledger_strict(ledger_file)
        except LedgerCorruptError as exc:
            return _invalid_holdout(FailureCode.HOLDOUT_EXPOSURE_BREACH, str(exc), config, pol, digest=digest)
        mismatch = _digest_mismatch_reason(digest, config)
        if mismatch is not None:
            if int(ledger.get("holdout_looks", 0)) >= 1:
                return _tampered_holdout(ctx, ledger, mismatch)
            return _invalid_holdout(FailureCode.FROZEN_INTEGRITY_VIOLATION, mismatch, config, pol, digest=digest)
        facts_map = dict(ledger.get("facts", {}))
        if digest in facts_map and ledger.get("status") == "committed":
            v_dig = vault_data_digest(
                vault_root, obs_holdout_df=config.obs_holdout_df, holdout_csv_path=config.holdout_csv_path
            )
            if facts_map[digest].get("eval_fingerprint") != compute_eval_fingerprint({"cfg_fp": cfg_fp}, v_dig):
                return _tampered_holdout(ctx, ledger, "eval config/vault changed on replay")
            return _recompute_cached(ctx, facts_map[digest], ledger)
        if ledger.get("status") == "in_progress":
            return _tampered_holdout(ctx, ledger, "interrupted prior holdout look")
        if int(ledger.get("holdout_looks", 0)) >= 1:
            return _tampered_holdout(ctx, ledger, f"refusing digest {digest} != {ledger.get('first_digest')}")
        return _execute_first_look(ctx, ledger)


# ---------------------------------------------------------------------------
# Preflight CLI Entrypoint (`python -m v3.host_runner preflight <app_dir>`)
# ---------------------------------------------------------------------------


def _run_preflight(app_dir, *, smoke, is_deep, timeout_s):
    pol, app_root = PolicyThresholds(), app_dir.resolve()
    payload: dict[str, Any] = {
        "ok": False, "app_dir": str(app_root), "committed_digest": None,
        "manifest_ok": False, "posterior_ok": False, "smoke_ok": None, "violations": [],
    }
    try:
        manifest = ManifestV2.from_yaml_file(app_root / "output" / "manifest.yaml")
        payload["manifest_ok"], payload["committed_digest"] = True, compute_bundle_digest(app_root)
    except SchemaError as exc:
        payload["violations"] = [viol_to_dict(_fail(FailureCode.SCHEMA_VALIDATION_ERROR, "preflight", str(exc)))]
        return payload, 1
    p_viols, post_sum = audit_all_posteriors(app_root, manifest, pol, is_deep)
    payload["posterior_summary"], payload["posterior_ok"] = post_sum, len(p_viols) == 0
    all_v = list(p_viols)
    if smoke:
        try:
            payload["smoke_ok"] = bool(CleanroomForecastProxy(app_root, timeout_s=timeout_s).smoke_check().get("ok"))
        except (CleanroomError, SchemaError) as exc:
            all_v.append(_fail(getattr(exc, "failure_code", FailureCode.CLEANROOM_REPLAY_MISMATCH), "preflight:smoke", str(exc)))
            payload["smoke_ok"] = False
    payload["violations"] = [viol_to_dict(v) for v in all_v]
    payload["ok"] = len(all_v) == 0
    return payload, (0 if payload["ok"] else 1)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint supporting `python -m v3.host_runner preflight <app_dir>`."""
    parser = argparse.ArgumentParser(prog="v3.host_runner", description="Host evaluation & preflight runner")
    sub = parser.add_subparsers(dest="command", required=True)
    pf = sub.add_parser("preflight", help="Validate manifest, digest, posteriors, and optional cleanroom smoke")
    pf.add_argument("app_dir", help="Visible study workspace directory")
    pf.add_argument("--smoke", action="store_true", help="Run cleanroom import/interface smoke check")
    pf.add_argument("--standard", action="store_true", help="Use standard (non-deep) ESS floor")
    pf.add_argument("--timeout", type=int, default=60, help="Cleanroom smoke timeout in seconds")
    args = parser.parse_args(list(argv) if argv is not None else None)
    if args.command == "preflight":
        result, rc = _run_preflight(
            Path(args.app_dir), smoke=bool(args.smoke), is_deep=not bool(args.standard), timeout_s=int(args.timeout)
        )
        print(json.dumps(result, indent=2, sort_keys=True))
        return rc
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
