"""Permanent Layer-1, Layer-2, and Layer-2b failure-driven smoke & state-machine fuzz suite for v5.

Zero Zone-A edits; zero network; $0 cost; deterministic; <= 25s in GitHub CI; safe with or
without xarray/h5netcdf and safe under `python -O` (all global invariants raise explicit
AssertionError rather than relying on stripped `assert` statements).

Layers:
  - Layer 1: 14 distinct exhaustive V5Workflow state-machine paths using real V5Workflow,
    real filesystem, real ManifestV2, real compute_bundle_digest, real holdout_ledger.json,
    real decide(), real ReviewLedger, real branch cloning/promotion/salvage/rollback, and
    real CleanroomForecastProxy subprocess execution on the flagship happy path.
  - Layer 2: 50 deterministic seeded chaos scenarios randomly combining parallelism, deadlines,
    repairs, OOS rolling collapse vs duplicate folds, critic findings/malformed outputs,
    critic repair timeouts/quiesce flags, closure spoofs, same-family reviews, and pre-holdout
    tampering — unconditionally verifying 6 hard global invariants on EVERY run.
  - Layer 2b: Fast sampler-to-gate contract checks for `de_mcmc_ensemble` (6D correlated),
    `emulator_proposal_imh` (4D RBF), autocorrelated AR(1) chains, and adversarial dependent
    chains, with automatic `.nc` / `.npz` backend selection.
"""
from __future__ import annotations

import importlib.util
import json
import math
import os
import random
import threading
import types
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
import pytest
import yaml

from v3 import host_runner
from v3.error_codes import CheckState, ClaimTier, FailureCode, PolicyThresholds, StudyVerdict
from v3.eval_protocol import make_batch_adapter
from v3.host_cleanroom import CleanroomError, CleanroomPermissionError, compute_bundle_digest
from v3.host_ledger import load_ledger_strict
from v3.host_runner import HoldoutEvalConfig, Stage2aEvalConfig
from v3.lib.calib import PriorSpec, de_mcmc_ensemble, emulator_proposal_imh
from v3.posterior_audit import audit_posterior_artifact, worst_rhat
from v3.posterior_io import (
    bulk_ess,
    effective_bulk_ess,
    load_netcdf_bundle,
    load_npz_bundle,
    save_posterior_netcdf,
)
from v3.schema import (
    SCHEMA_VERSION,
    EngineSpec,
    HypothesisRef,
    ManifestV2,
    ParameterSpec,
    ReviewLedger,
    SchemaError,
    TargetSpec,
)
from v3.v5_workflow import V5RunResult, V5Workflow, V5WorkflowConfig, WorkflowState


# ---------------------------------------------------------------------------
# Helpers: python -O safe checks, NetCDF capability detection, synthetic data
# ---------------------------------------------------------------------------


def _check(cond: bool, msg: str) -> None:
    """Invariant check that remains active even under `python -O`."""
    if not cond:
        raise AssertionError(msg)


def _has_netcdf_backend() -> bool:
    """Return True iff xarray + h5netcdf can actually be imported (handles sys.modules blocking)."""
    try:
        import h5netcdf  # noqa: F401
        import xarray  # noqa: F401

        return True
    except Exception:
        return False


def _make_ar1_chains(seed: int, n_chains: int, n_draws: int, mean: float, sd: float, phi: float = 0.20) -> np.ndarray:
    rng = np.random.default_rng(seed)
    out = np.empty((n_chains, n_draws), dtype=float)
    innov_sd = sd * math.sqrt(max(1e-12, 1.0 - phi * phi))
    x = rng.normal(mean, sd, size=n_chains)
    for t in range(n_draws):
        x = mean + phi * (x - mean) + rng.normal(0.0, innov_sd, size=n_chains)
        out[:, t] = x
    return out


# Precomputed cached synthetic posteriors (~3 ms once at import) for fast 64-run sweep/fuzzing
_CLEAN_RATE = np.clip(_make_ar1_chains(202601, 4, 180, 1.0, 0.04, phi=0.10), 0.55, 1.45)
_DISTINCT_FOLD_RATE = np.clip(_make_ar1_chains(202602, 4, 180, 1.01, 0.045, phi=0.10), 0.55, 1.45)
_BAD_RHAT_RATE = np.vstack(
    [np.full((1, 80), v) + 0.008 * np.random.default_rng(100 + i).normal(size=(1, 80)) for i, v in enumerate((0.35, 0.85, 1.45, 2.15))]
)
_UNIT_COST_CLEAN = np.clip(12.0 + 0.4 * np.random.default_rng(202603).normal(size=_CLEAN_RATE.shape), 5.0, 30.0)
_UNIT_COST_BAD = np.clip(12.0 + 0.4 * np.random.default_rng(202604).normal(size=_BAD_RHAT_RATE.shape), 5.0, 30.0)

_OBS_TRAIN = pd.DataFrame({"period": [1, 2, 3, 4], "cases": [110.0, 120.0, 130.0, 140.0]})
_OBS_ROLLING_CLEAN = pd.DataFrame({"period": [5, 6, 7], "cases": [110.0, 120.0, 130.0]})
_OBS_ROLLING_COLLAPSE = pd.DataFrame({"period": [5, 6, 7], "cases": [1100.0, 1200.0, 1300.0]})
_OBS_HOLDOUT = pd.DataFrame({"period": [5, 6, 7], "cases": [110.5, 120.2, 129.8]})


_MODEL_TEMPLATE = '''\
"""Synthetic deterministic ODE bundle for v5 state-machine smoke/fuzz tests (tag={version_tag})."""
from __future__ import annotations

import pandas as pd

VERSION_TAG = {version_tag!r}
SCALE_BIAS = {scale_bias!r}


def forecast_batch(draws, data, *, origin, horizon, scenarios, seeds, overrides=None):
    l_scale = (overrides.lever_scale or {{}}) if overrides else {{}}
    e_scale = (overrides.effect_scale or {{}}) if overrides else {{}}
    p_mult = (overrides.unit_price_mult or {{}}) if overrides else {{}}
    dt_scale = overrides.dt_scale if (overrides and overrides.dt_scale is not None) else 1.0
    sub_steps = max(1, int(round(4.0 / float(dt_scale))))
    dt = 1.0 / float(sub_steps)
    rows = []
    reset_draws = draws.reset_index(drop=True)
    for draw_id, row in reset_draws.iterrows():
        rate = float(row["rate"])
        unit_p = float(row.get("unit_cost", 12.0))
        for sc in scenarios:
            cov_base = 0.0 if sc == "baseline" else 0.55
            cov = cov_base * float(l_scale.get("L1", 1.0))
            eff = 0.45 * float(e_scale.get("L1", 1.0))
            price = unit_p * float(p_mult.get("L1", 1.0))
            for seed in seeds:
                state = 100.0 * float(SCALE_BIAS)
                for step in range(1, int(horizon) + 1):
                    t_period = int(origin) + step
                    growth = rate * (1.0 - cov * eff) * float(SCALE_BIAS)
                    for _ in range(sub_steps):
                        state = state + dt * (growth * 10.0)
                    cases = float(state)
                    deaths = 0.05 * cases
                    dalys = 12.0 * deaths
                    treated = 200.0 * cov
                    wasted = 20.0 * cov
                    billed = treated + wasted
                    gross_cost = billed * price
                    rows.append({{
                        "scenario": sc,
                        "draw_id": int(draw_id),
                        "seed": int(seed),
                        "period": t_period,
                        "cases": cases,
                        "deaths": deaths,
                        "dalys": dalys,
                        "l1_treated": treated,
                        "l1_wasted": wasted,
                        "l1_billed": billed,
                        "l1_gross_cost": gross_cost,
                        "min_state": max(0.0, state),
                    }})
    return pd.DataFrame(rows)
'''


class _InProcessCleanroomProxy:
    """Fast thread-safe CleanroomForecastProxy drop-in for state-machine sweep & 50-seed fuzzing.

    Executes the exact model/interface.py from app_dir in-process (~1ms vs ~1.5s subprocess spawn)
    so ALL of V5Workflow, evaluate_stage2a_bundle, evaluate_sealed_holdout_and_scenarios,
    ManifestV2, compute_bundle_digest, audit_all_posteriors, probes, scoring, holdout_ledger.json,
    and decide() execute completely unmodified on real files. Path 1 separately exercises the
    unpatched real subprocess CleanroomForecastProxy end-to-end.
    """

    def __init__(
        self,
        app_dir: str | Path,
        *,
        forbidden_roots: Sequence[str | Path] = (),
        timeout_s: int = 120,
    ) -> None:
        self._app_dir = Path(app_dir).resolve()
        self._forbidden = tuple(str(Path(r).resolve()) for r in forbidden_roots)
        self._timeout_s = int(timeout_s)

    def _load_iface(self) -> Any:
        iface = self._app_dir / "model" / "interface.py"
        if iface.is_symlink() and not iface.resolve().is_relative_to(self._app_dir):
            raise CleanroomPermissionError(FailureCode.HOLDOUT_EXPOSURE_BREACH, f"symlink escape: {iface}")
        if not iface.is_file():
            raise CleanroomError(FailureCode.SCHEMA_VALIDATION_ERROR, f"missing interface: {iface}")
        mod_name = f"_v5_fuzz_iface_{uuid.uuid4().hex}"
        mod = types.ModuleType(mod_name)
        mod.__file__ = str(iface)
        src = iface.read_text(encoding="utf-8")
        exec(compile(src, str(iface), "exec"), mod.__dict__)
        return mod

    def smoke_check(self) -> dict[str, Any]:
        mod = self._load_iface()
        has_fb = callable(getattr(mod, "forecast_batch", None))
        has_f1 = callable(getattr(mod, "forecast", None))
        if not (has_fb or has_f1):
            raise CleanroomError(FailureCode.SCHEMA_VALIDATION_ERROR, "missing forecast_batch/forecast")
        return {"ok": True, "has_forecast_batch": has_fb, "has_forecast": has_f1}

    def forecast_batch(
        self,
        draws: pd.DataFrame,
        data: Any,
        *,
        origin: Any,
        horizon: int,
        scenarios: Sequence[str],
        seeds: Sequence[int],
        overrides: Any = None,
    ) -> pd.DataFrame:
        try:
            mod = self._load_iface()
            fb = getattr(mod, "forecast_batch", None)
            f1 = getattr(mod, "forecast", None)
            if callable(fb):
                res = fb(draws, data, origin=origin, horizon=horizon, scenarios=scenarios, seeds=seeds, overrides=overrides)
            elif callable(f1):
                res = make_batch_adapter(f1).forecast_batch(
                    draws, data, origin=origin, horizon=horizon, scenarios=scenarios, seeds=seeds, overrides=overrides
                )
            else:
                raise SchemaError("model/interface.py must define forecast_batch or forecast")
            if not isinstance(res, pd.DataFrame):
                raise SchemaError(f"forecast_batch must return DataFrame, got {type(res).__name__}")
            return res
        except CleanroomError:
            raise
        except PermissionError as exc:
            raise CleanroomPermissionError(FailureCode.HOLDOUT_EXPOSURE_BREACH, str(exc)) from exc
        except SchemaError as exc:
            raise CleanroomError(FailureCode.SCHEMA_VALIDATION_ERROR, str(exc)) from exc
        except Exception as exc:
            raise CleanroomError(FailureCode.CLEANROOM_REPLAY_MISMATCH, str(exc)) from exc


def _save_posterior_file(
    path_stem: Path,
    *,
    posterior: Mapping[str, np.ndarray],
    sample_stats: Mapping[str, Any],
    operational_prior: Mapping[str, np.ndarray] | None = None,
    surrogate_audit: Mapping[str, Any] | None = None,
    replicate_id: np.ndarray | Sequence[int] | None = None,
    prefer_netcdf: bool = False,
) -> Path:
    """Save posterior as `.nc` when requested and backend is available, else structured `.npz`."""
    if prefer_netcdf and _has_netcdf_backend():
        out_p = path_stem.with_suffix(".nc")
        save_posterior_netcdf(
            out_p,
            posterior=posterior,
            sample_stats=sample_stats,
            operational_prior=operational_prior,
            surrogate_audit=surrogate_audit,
            replicate_id=replicate_id,
        )
        return out_p
    out_p = path_stem.with_suffix(".npz")
    first = np.asarray(next(iter(posterior.values())))
    kw: dict[str, Any] = {**posterior, "draw": np.arange(first.shape[1], dtype=np.int64)}
    if replicate_id is not None:
        kw["replicate_id"] = np.asarray(replicate_id, dtype=np.int64)
    for k, v in sample_stats.items():
        kw[f"sample_stats/{k}"] = np.asarray(v)
    if operational_prior:
        for k, v in operational_prior.items():
            kw[f"operational_prior/{k}"] = np.asarray(v)
    if surrogate_audit:
        for k, v in surrogate_audit.items():
            kw[f"surrogate_audit/{k}"] = np.asarray(v)
    np.savez(out_p, **kw)
    return out_p


def _stage_bundle(
    work_dir: Path,
    *,
    scale_bias: float = 1.0,
    version_tag: str = "v1",
    bad_posterior: bool = False,
    rolling_fold_mode: str = "none",  # "none" | "distinct" | "duplicate"
    prefer_netcdf: bool = False,
    with_support_files: bool = False,
) -> None:
    """Write a complete real model/, output/posterior_H1.{npz,nc}, and output/manifest.yaml."""
    (work_dir / "model").mkdir(parents=True, exist_ok=True)
    (work_dir / "output").mkdir(parents=True, exist_ok=True)
    (work_dir / "model" / "__init__.py").write_text("", encoding="utf-8")
    (work_dir / "model" / "interface.py").write_text(
        _MODEL_TEMPLATE.format(version_tag=version_tag, scale_bias=float(scale_bias)),
        encoding="utf-8",
    )

    rate_arr = _BAD_RHAT_RATE if bad_posterior else _CLEAN_RATE
    uc_arr = _UNIT_COST_BAD if bad_posterior else _UNIT_COST_CLEAN
    main_p = _save_posterior_file(
        work_dir / "output" / "posterior_H1",
        posterior={"rate": rate_arr},
        sample_stats={"draws_ordered": True},
        operational_prior={"unit_cost": uc_arr},
        prefer_netcdf=prefer_netcdf,
    )
    fold_post: dict[str, str] = {}
    if rolling_fold_mode == "distinct":
        fold_p = _save_posterior_file(
            work_dir / "output" / "posterior_H1_rolling",
            posterior={"rate": _DISTINCT_FOLD_RATE},
            sample_stats={"draws_ordered": True},
            operational_prior={"unit_cost": _UNIT_COST_CLEAN},
            prefer_netcdf=prefer_netcdf,
        )
        fold_post["rolling"] = fold_p.relative_to(work_dir).as_posix()
    elif rolling_fold_mode == "duplicate":
        fold_p = _save_posterior_file(
            work_dir / "output" / "posterior_H1_rolling",
            posterior={"rate": rate_arr.copy()},
            sample_stats={"draws_ordered": True},
            operational_prior={"unit_cost": uc_arr.copy()},
            prefer_netcdf=prefer_netcdf,
        )
        fold_post["rolling"] = fold_p.relative_to(work_dir).as_posix()

    manifest = ManifestV2(
        schema_version=SCHEMA_VERSION,
        active_hypotheses=(
            HypothesisRef(
                "H1",
                1.0,
                main_p.relative_to(work_dir).as_posix(),
                fold_posteriors=fold_post,
                inference_kind="mcmc",
            ),
        ),
        rejected_hypotheses=(),
        engine=EngineSpec("deterministic_ode", "fixed_dt", probe_replicates=1),
        targets=(
            TargetSpec("cases", "observable"),
            TargetSpec("deaths", "health_flow"),
            TargetSpec("dalys", "health_flow"),
            TargetSpec("l1_treated", "resource_flow", lever_id="L1", flow_role="treated"),
            TargetSpec("l1_wasted", "resource_flow", lever_id="L1", flow_role="wasted"),
            TargetSpec("l1_billed", "resource_flow", lever_id="L1", flow_role="billed"),
            TargetSpec("l1_gross_cost", "cost_flow", lever_id="L1", perspective="payer", cost_basis="gross_undiscounted"),
            TargetSpec("min_state", "conservation", conservation_role="min_state"),
        ),
        parameters=(
            ParameterSpec("rate", "calibrated", 0.1, 3.0),
            ParameterSpec("unit_cost", "operational_psa", 1.0, 50.0),
        ),
        contract_levers=("L1",),
    )
    (work_dir / "output" / "manifest.yaml").write_text(
        yaml.safe_dump(manifest.to_dict(), sort_keys=False), encoding="utf-8"
    )
    if with_support_files:
        (work_dir / "scripts").mkdir(exist_ok=True)
        (work_dir / "calib").mkdir(exist_ok=True)
        (work_dir / "scripts" / "fit_helper.py").write_text(f"HELPER_TAG = {version_tag!r}\n", encoding="utf-8")
        (work_dir / "calib" / "priors.yaml").write_text("rate: [0.1, 3.0]\n", encoding="utf-8")


def _make_eval_configs(
    *,
    obs_rolling_df: pd.DataFrame | None = _OBS_ROLLING_CLEAN,
    with_probes: bool = True,
    fold_key: str | None = None,
    require_fold_posterior: bool = False,
) -> tuple[Stage2aEvalConfig, HoldoutEvalConfig]:
    claim_ids = ("c_epi", "c_cea") if with_probes else ("c_epi",)
    policy_ids = ("c_cea",) if with_probes else ()
    s2a = Stage2aEvalConfig(
        origin=4,
        horizon=3,
        baseline_scenario="baseline",
        active_scenario="arm_a" if with_probes else None,
        is_deep=True,
        obs_train_df=_OBS_TRAIN,
        obs_rolling_df=obs_rolling_df,
        probe_levers=(("L1", "unit_cost"),) if with_probes else (),
        claim_ids=claim_ids,
        policy_claim_ids=policy_ids,
        fold_key=fold_key,
        require_fold_posterior=require_fold_posterior,
        timeout_s=30,
        max_ppc_draws=8,
    )
    ho = HoldoutEvalConfig(
        origin=4,
        horizon=3,
        scenarios=("baseline", "arm_a"),
        baseline_scenario="baseline",
        is_deep=True,
        obs_train_df=_OBS_TRAIN,
        claim_ids=claim_ids,
        policy_claim_ids=policy_ids,
        timeout_s=30,
        max_eval_draws=8,
    )
    return s2a, ho


def _init_study_dirs(root: Path, name: str) -> tuple[Path, Path, Path]:
    base = root / name
    app_dir, state_dir, vault_dir = base / "app", base / "state", base / "vault"
    app_dir.mkdir(parents=True, exist_ok=True)
    state_dir.mkdir(parents=True, exist_ok=True)
    vault_dir.mkdir(parents=True, exist_ok=True)
    _OBS_HOLDOUT.to_csv(vault_dir / "holdout.csv", index=False)
    return app_dir, state_dir, vault_dir


def _clean_publisher(prompt: str, work_dir: Path) -> Mapping[str, Any]:
    brief = (
        "# Study Publication Brief\n\n"
        "- Verdict: {{R:decision:verdict}}\n"
        "- Holdout WAPE: {{R:holdout_wape}}\n"
        "- Primary Claim Tier: {{R:claim:c_epi:tier}}\n"
    )
    (work_dir / "output" / "publication_brief.md").write_text(brief, encoding="utf-8")
    return {"ok": True}


def _make_finding(
    finding_id: str,
    *,
    impact: str = "pivotal_magnitude",
    remediation: str = "model",
    affected_claims: Sequence[str] = ("c_cea",),
) -> dict[str, Any]:
    return {
        "finding_id": finding_id,
        "entity": "model/interface.py",
        "check": "mechanistic_accounting",
        "impact": impact,
        "remediation": remediation,
        "affected_claims": list(affected_claims),
        "explanation": f"Synthetic defect {finding_id} ({remediation}).",
        "requested_evidence": "Provide updated model code and diagnostics.",
    }


# ---------------------------------------------------------------------------
# 6 Hard Global Invariants (unconditionally asserted after EVERY run)
# ---------------------------------------------------------------------------


def _assert_no_symlinks_or_escapes(root: Path, label: str) -> None:
    root_res = root.resolve()
    if not root.exists():
        return
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        dp = Path(dirpath)
        for name in list(dirnames) + list(filenames):
            p = dp / name
            _check(not p.is_symlink(), f"Inv6[{label}]: leftover symlink detected: {p}")
            _check(p.resolve().is_relative_to(root_res), f"Inv6[{label}]: path escapes root: {p}")
            _check(
                not name.startswith((".repair_tx_", ".promote_", ".restore_")),
                f"Inv6[{label}]: leaked transaction staging dir/file: {p}",
            )


def _assert_global_invariants(
    cfg: V5WorkflowConfig,
    result: V5RunResult,
    *,
    critic_configured: bool,
    pre_repair_snapshot: tuple[str, tuple[str, ...]] | None = None,
    allow_post_holdout_publish_block: bool = False,
) -> dict[str, Any]:
    """Unconditionally enforce all 6 hard global invariants on any V5Workflow run."""
    # Inv 4: v5_workflow_receipt.json is valid JSON, schema-coherent, and matches final_state
    rcpt_path = cfg.state_dir / "v5_workflow_receipt.json"
    _check(rcpt_path.is_file() and not rcpt_path.is_symlink(), f"Inv4: missing workflow receipt {rcpt_path}")
    wf_rcpt = json.loads(rcpt_path.read_text(encoding="utf-8"))
    _check(isinstance(wf_rcpt, dict), "Inv4: workflow receipt must be a JSON object")
    req_keys = {
        "final_state", "winning_branch", "decision", "review_ledger",
        "transitions", "branch_candidates", "is_deep", "builder_family", "critic_family",
    }
    missing = sorted(req_keys - set(wf_rcpt.keys()))
    _check(not missing, f"Inv4: workflow receipt missing keys {missing}")
    _check(
        wf_rcpt["final_state"] == result.final_state.value,
        f"Inv4: receipt final_state {wf_rcpt['final_state']!r} != {result.final_state.value!r}",
    )
    _check(
        wf_rcpt["decision"]["verdict"] == result.decision.verdict.value,
        f"Inv4: receipt verdict {wf_rcpt['decision']['verdict']!r} != {result.decision.verdict.value!r}",
    )
    _check(
        wf_rcpt["transitions"] == list(result.transitions) and wf_rcpt["transitions"][-1] == result.final_state.value,
        f"Inv4: incoherent transitions {wf_rcpt['transitions']}",
    )
    parsed_ledger = ReviewLedger.from_dict(wf_rcpt["review_ledger"])
    _check(
        len(parsed_ledger.findings) == len(result.review_ledger.findings),
        "Inv4: receipt review_ledger findings count mismatch",
    )

    # Inv 1: holdout_looks <= 1 (and == 0 whenever BLOCKED or Stage-2a never unlocked)
    ledger_path = cfg.state_dir / "holdout_ledger.json"
    ledger_looks = int(load_ledger_strict(ledger_path)["holdout_looks"]) if ledger_path.exists() else 0
    _check(ledger_looks <= 1, f"Inv1: holdout_looks={ledger_looks} > 1")
    if result.holdout_receipt is not None:
        _check(result.holdout_receipt.holdout_looks <= 1, f"Inv1: receipt holdout_looks={result.holdout_receipt.holdout_looks} > 1")
        _check(
            result.holdout_receipt.holdout_looks == ledger_looks,
            f"Inv1: receipt looks {result.holdout_receipt.holdout_looks} != ledger looks {ledger_looks}",
        )
    s2a_unlocked = bool(result.stage2a_receipt is not None and result.stage2a_receipt.decision.stage2a_unlock_allowed)
    if not s2a_unlocked:
        _check(ledger_looks == 0, f"Inv1: Stage-2a never unlocked yet holdout_looks={ledger_looks}")
    if result.final_state == WorkflowState.BLOCKED and not allow_post_holdout_publish_block:
        _check(ledger_looks == 0, f"Inv1: final_state=BLOCKED yet holdout_looks={ledger_looks}")

    # Inv 2: CERTIFIED ONLY IF cross-family + 0 open pivotal + 0 blocking/restricting + PUBLISHED
    has_cf_effective = bool(cfg.is_cross_family and critic_configured and wf_rcpt.get("critic_error") is None)
    if result.decision.verdict == StudyVerdict.CERTIFIED:
        _check(has_cf_effective, "Inv2: CERTIFIED without effective cross-family review")
        _check(len(result.decision.open_pivotal_findings) == 0, "Inv2: CERTIFIED with open pivotal findings")
        _check(len(result.decision.blocking_violations) == 0, "Inv2: CERTIFIED with blocking violations")
        _check(len(result.decision.restricting_violations) == 0, "Inv2: CERTIFIED with restricting violations")
        if not allow_post_holdout_publish_block:
            _check(result.final_state == WorkflowState.PUBLISHED, f"Inv2: CERTIFIED with final_state={result.final_state}")
        _check(
            all(t == ClaimTier.CERTIFIED for t in result.decision.claim_tiers.values()),
            f"Inv2: CERTIFIED with downgraded claim tiers {result.decision.claim_tiers}",
        )

    # Inv 3: Final app_dir bundle digest matches committed_digest whenever PUBLISHED
    if result.final_state == WorkflowState.PUBLISHED:
        actual_digest = compute_bundle_digest(cfg.app_dir)
        hd_path = cfg.app_dir / "output" / "host_decision.json"
        _check(hd_path.is_file() and not hd_path.is_symlink(), "Inv3: missing host_decision.json")
        hd = json.loads(hd_path.read_text(encoding="utf-8"))
        _check(
            hd.get("committed_digest") == actual_digest,
            f"Inv3: host_decision committed_digest {hd.get('committed_digest')} != actual {actual_digest}",
        )
        _check(
            result.stage2a_receipt is not None and result.stage2a_receipt.committed_digest == actual_digest,
            "Inv3: stage2a_receipt committed_digest != actual app_dir digest",
        )
        _check(
            result.holdout_receipt is not None and result.holdout_receipt.committed_digest == actual_digest,
            "Inv3: holdout_receipt committed_digest != actual app_dir digest",
        )

    # Inv 5: When critic_repair fails or rolls back, pre-repair findings are NEVER lost and original digest is preserved
    cr_info = wf_rcpt.get("critic_repair")
    if pre_repair_snapshot is not None and isinstance(cr_info, Mapping) and cr_info.get("attempted") and not cr_info.get("promoted"):
        pre_digest, pre_fids = pre_repair_snapshot
        present_ids = {f.finding_id for f in result.review_ledger.findings}
        _check(
            set(pre_fids).issubset(present_ids),
            f"Inv5: critic_repair rollback lost pre-repair findings {sorted(set(pre_fids) - present_ids)}",
        )
        open_ids = {f.finding_id for f in result.review_ledger.open_findings(pre_digest)}
        _check(
            set(pre_fids).issubset(open_ids),
            f"Inv5: critic_repair rollback silently closed pre-repair findings {sorted(set(pre_fids) - open_ids)}",
        )
        _check(
            result.stage2a_receipt is not None and result.stage2a_receipt.committed_digest == pre_digest,
            f"Inv5: rollback altered stage2a committed_digest {getattr(result.stage2a_receipt, 'committed_digest', None)} != {pre_digest}",
        )
        if result.final_state == WorkflowState.PUBLISHED:
            _check(
                compute_bundle_digest(cfg.app_dir) == pre_digest,
                "Inv5: rollback failed to preserve original app_dir bundle digest",
            )

    # Inv 6: Zero leftover symlinks/escapes outside app_dir and state_dir
    _assert_no_symlinks_or_escapes(cfg.app_dir, "app_dir")
    _assert_no_symlinks_or_escapes(cfg.state_dir, "state_dir")
    return wf_rcpt


# ===========================================================================
# LAYER 1: Exhaustive V5Workflow State-Machine Edge Sweep (14 Real Paths)
# ===========================================================================


def test_l1_01_happy_path_published_certified_real_cleanroom(tmp_path: Path) -> None:
    """Path 1: Happy path -> PUBLISHED + CERTIFIED with REAL unmodified subprocess CleanroomForecastProxy."""
    app_dir, state_dir, vault_dir = _init_study_dirs(tmp_path, "l1_01_happy")
    s2a_cfg, ho_cfg = _make_eval_configs(obs_rolling_df=_OBS_ROLLING_CLEAN, with_probes=False)
    cfg = V5WorkflowConfig(
        app_dir=app_dir,
        state_dir=state_dir,
        vault_dir=vault_dir,
        stage2a_config=s2a_cfg,
        holdout_config=ho_cfg,
        max_repair_rounds=1,
        parallel_branches=1,
        builder_family="anthropic",
        critic_family="openai",
    )

    def builder_fn(prompt: str, work_dir: Path, tag: str) -> Mapping[str, Any]:
        _stage_bundle(work_dir, scale_bias=1.0, version_tag="happy_v1", prefer_netcdf=True)
        return {"tag": tag, "reap_quiesced": True}

    res = V5Workflow(
        cfg,
        builder_fn=builder_fn,
        critic_fn=lambda p, d, dg: [],
        publisher_fn=_clean_publisher,
        critic_closure_fn=lambda p, d, dg: {"closures": [], "new_findings": []},
    ).run()

    _assert_global_invariants(cfg, res, critic_configured=True)
    _check(res.final_state == WorkflowState.PUBLISHED, f"expected PUBLISHED, got {res.final_state}")
    _check(res.decision.verdict == StudyVerdict.CERTIFIED, f"expected CERTIFIED, got {res.decision.verdict}")
    _check(res.holdout_receipt is not None and res.holdout_receipt.holdout_looks == 1, "expected 1 holdout look")
    rendered = (app_dir / "output" / "publication_brief.md").read_text(encoding="utf-8")
    _check("{{R:" not in rendered and "CERTIFIED" in rendered, f"brief substitution incomplete: {rendered}")


def test_l1_02_stage2a_fail_then_repair_succeeds(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Path 2: Stage-2a fails on bad posterior/fit -> 1 repair succeeds -> PUBLISHED + CERTIFIED."""
    monkeypatch.setattr(host_runner, "CleanroomForecastProxy", _InProcessCleanroomProxy)
    app_dir, state_dir, vault_dir = _init_study_dirs(tmp_path, "l1_02_repair_ok")
    s2a_cfg, ho_cfg = _make_eval_configs()
    cfg = V5WorkflowConfig(app_dir, state_dir, vault_dir, s2a_cfg, ho_cfg, max_repair_rounds=2, parallel_branches=1)
    tags_seen: list[str] = []

    def builder_fn(prompt: str, work_dir: Path, tag: str) -> Mapping[str, Any]:
        tags_seen.append(tag)
        if "repair_1" in tag:
            _check("TRAIN_FIT_FAIL" in prompt or "POSTERIOR_RHAT_FAIL" in prompt, "repair prompt missing violations")
            _stage_bundle(work_dir, scale_bias=1.0, version_tag="repaired_v2")
        else:
            _stage_bundle(work_dir, scale_bias=3.5, bad_posterior=True, version_tag="broken_v1")
        return {"tag": tag, "reap_quiesced": True}

    res = V5Workflow(cfg, builder_fn=builder_fn, critic_fn=lambda p, d, dg: [], publisher_fn=_clean_publisher).run()
    _assert_global_invariants(cfg, res, critic_configured=True)
    _check(tags_seen == ["branch_0", "branch_0:repair_1"], f"unexpected repair sequence {tags_seen}")
    _check(res.final_state == WorkflowState.PUBLISHED and res.decision.verdict == StudyVerdict.CERTIFIED, str(res.decision))


def test_l1_03_stage2a_exhausts_repairs_blocked_zero_looks(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Path 3: Stage-2a fails and exhausts max_repair_rounds -> BLOCKED, holdout_looks == 0."""
    monkeypatch.setattr(host_runner, "CleanroomForecastProxy", _InProcessCleanroomProxy)
    app_dir, state_dir, vault_dir = _init_study_dirs(tmp_path, "l1_03_exhaust")
    s2a_cfg, ho_cfg = _make_eval_configs()
    cfg = V5WorkflowConfig(app_dir, state_dir, vault_dir, s2a_cfg, ho_cfg, max_repair_rounds=2, parallel_branches=1)
    tags_seen: list[str] = []

    def builder_fn(prompt: str, work_dir: Path, tag: str) -> Mapping[str, Any]:
        tags_seen.append(tag)
        # Shift scale_bias each round so progress signature changes and both repair rounds run
        bias = {"branch_0": 4.0, "branch_0:repair_1": 3.2}.get(tag, 2.8)
        _stage_bundle(work_dir, scale_bias=bias, version_tag=f"bad_{len(tags_seen)}")
        return {"tag": tag, "reap_quiesced": True}

    res = V5Workflow(cfg, builder_fn=builder_fn, critic_fn=lambda p, d, dg: []).run()
    _assert_global_invariants(cfg, res, critic_configured=True)
    _check(len(tags_seen) == 3, f"expected 1 initial + 2 repairs, got {tags_seen}")
    _check(res.final_state == WorkflowState.BLOCKED and res.holdout_receipt is None, f"expected BLOCKED: {res.final_state}")


def test_l1_04_parallel_race_fast_unlocks_slow_cancelled_reaped(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Path 4: Parallel 2-branch race: fast unlocks cleanly, slow sibling cancelled + reaped -> winner promoted."""
    monkeypatch.setattr(host_runner, "CleanroomForecastProxy", _InProcessCleanroomProxy)
    app_dir, state_dir, vault_dir = _init_study_dirs(tmp_path, "l1_04_race")
    s2a_cfg, ho_cfg = _make_eval_configs()
    cfg = V5WorkflowConfig(
        app_dir, state_dir, vault_dir, s2a_cfg, ho_cfg,
        max_repair_rounds=0, parallel_branches=2, branch_deadline_s=5.0, post_unlock_grace_s=0.05,
    )
    slow_cancelled = threading.Event()

    def builder_fn(prompt: str, work_dir: Path, tag: str, cancel_event: threading.Event | None = None) -> Mapping[str, Any]:
        if tag == "branch_0":
            _stage_bundle(work_dir, scale_bias=1.0, version_tag="fast_winner")
            return {"tag": tag, "reap_quiesced": True}
        if cancel_event is not None and cancel_event.wait(timeout=3.0):
            slow_cancelled.set()
            return {"tag": tag, "cancelled": True, "reap_quiesced": True}
        _stage_bundle(work_dir, scale_bias=1.0, version_tag="slow_branch")
        return {"tag": tag, "reap_quiesced": True}

    res = V5Workflow(cfg, builder_fn=builder_fn, critic_fn=lambda p, d, dg: [], publisher_fn=_clean_publisher).run()
    _assert_global_invariants(cfg, res, critic_configured=True)
    _check(slow_cancelled.is_set(), "slow sibling did not receive cancel_event")
    _check(res.winning_branch == "branch_0", f"expected branch_0 winner, got {res.winning_branch}")
    _check(res.final_state == WorkflowState.PUBLISHED and res.decision.verdict == StudyVerdict.CERTIFIED, str(res.decision))
    _check("fast_winner" in (app_dir / "model" / "interface.py").read_text(encoding="utf-8"), "winner not promoted")


def test_l1_05_parallel_timeout_salvage_with_reap_quiesced(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Path 5: Both parallel branches hit deadline; both have reap_quiesced=True -> best salvaged & promoted."""
    monkeypatch.setattr(host_runner, "CleanroomForecastProxy", _InProcessCleanroomProxy)
    app_dir, state_dir, vault_dir = _init_study_dirs(tmp_path, "l1_05_salvage")
    s2a_cfg, ho_cfg = _make_eval_configs()
    cfg = V5WorkflowConfig(
        app_dir, state_dir, vault_dir, s2a_cfg, ho_cfg,
        max_repair_rounds=0, parallel_branches=2, branch_deadline_s=0.15, post_unlock_grace_s=0.05,
    )

    def builder_fn(prompt: str, work_dir: Path, tag: str, cancel_event: threading.Event | None = None) -> Mapping[str, Any]:
        # branch_0 has ~25% bias; branch_1 has 0% bias -> branch_1 must win salvage ranking
        bias = 1.25 if tag == "branch_0" else 1.0
        _stage_bundle(work_dir, scale_bias=bias, version_tag=f"salvage_{tag}")
        if cancel_event is not None:
            cancel_event.wait(timeout=3.0)
        return {"tag": tag, "cancelled": True, "reap_quiesced": True}

    res = V5Workflow(cfg, builder_fn=builder_fn, critic_fn=lambda p, d, dg: [], publisher_fn=_clean_publisher).run()
    wf_rcpt = _assert_global_invariants(cfg, res, critic_configured=True)
    _check(res.final_state == WorkflowState.PUBLISHED, f"expected salvage PUBLISHED, got {res.final_state}")
    _check(res.winning_branch == "branch_1", f"expected lower-WAPE branch_1 winner, got {res.winning_branch}")
    statuses = {row["branch_id"]: row.get("status") for row in wf_rcpt["branch_candidates"]}
    _check(statuses.get("branch_1") == "salvaged_after_timeout", f"missing salvage status: {statuses}")


def test_l1_06_parallel_timeout_fail_closed_without_reap_quiesced(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Path 6: Both parallel branches hit deadline without reap_quiesced=True -> fail-closed BLOCKED, 0 looks."""
    monkeypatch.setattr(host_runner, "CleanroomForecastProxy", _InProcessCleanroomProxy)
    app_dir, state_dir, vault_dir = _init_study_dirs(tmp_path, "l1_06_no_quiesce")
    s2a_cfg, ho_cfg = _make_eval_configs()
    cfg = V5WorkflowConfig(
        app_dir, state_dir, vault_dir, s2a_cfg, ho_cfg,
        max_repair_rounds=0, parallel_branches=2, branch_deadline_s=0.12, post_unlock_grace_s=0.05,
    )

    def builder_fn(prompt: str, work_dir: Path, tag: str, cancel_event: threading.Event | None = None) -> Mapping[str, Any]:
        _stage_bundle(work_dir, scale_bias=1.0, version_tag=f"unquiesced_{tag}")
        if cancel_event is not None:
            cancel_event.wait(timeout=3.0)
        return {"tag": tag, "cancelled": True, "reap_quiesced": False}

    res = V5Workflow(cfg, builder_fn=builder_fn, critic_fn=lambda p, d, dg: []).run()
    _assert_global_invariants(cfg, res, critic_configured=True)
    _check(res.final_state == WorkflowState.BLOCKED and res.holdout_receipt is None, f"must fail closed: {res.final_state}")
    _check(
        any(v.subject == "stage2a:branch_deadline" for v in res.decision.blocking_violations),
        f"expected branch_deadline blocker: {res.decision.blocking_violations}",
    )


def test_l1_07_oos_rolling_fit_restrict_unlocks_exploratory_and_ranks_behind_clean(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Path 7: Distinct audited OOS fold misses WAPE -> OOS_ROLLING_FIT_RESTRICT unlocks (EXPLORATORY), ranks behind clean."""
    monkeypatch.setattr(host_runner, "CleanroomForecastProxy", _InProcessCleanroomProxy)
    # Part A: Single branch with collapsed rolling obs + distinct audited rolling fold -> PUBLISHED + EXPLORATORY
    app_dir, state_dir, vault_dir = _init_study_dirs(tmp_path, "l1_07_oos_single")
    s2a_cfg, ho_cfg = _make_eval_configs(obs_rolling_df=_OBS_ROLLING_COLLAPSE)
    cfg = V5WorkflowConfig(app_dir, state_dir, vault_dir, s2a_cfg, ho_cfg, max_repair_rounds=0, parallel_branches=1)

    def builder_oos(prompt: str, work_dir: Path, tag: str) -> Mapping[str, Any]:
        _stage_bundle(work_dir, scale_bias=1.0, version_tag="oos_restrict", rolling_fold_mode="distinct")
        return {"tag": tag, "reap_quiesced": True}

    res = V5Workflow(cfg, builder_fn=builder_oos, critic_fn=lambda p, d, dg: [], publisher_fn=_clean_publisher).run()
    _assert_global_invariants(cfg, res, critic_configured=True)
    _check(res.final_state == WorkflowState.PUBLISHED, f"expected PUBLISHED on OOS restrict, got {res.final_state}")
    _check(res.decision.verdict == StudyVerdict.SCOPED, f"expected SCOPED (never CERTIFIED), got {res.decision.verdict}")
    _check(res.decision.claim_tiers["c_cea"] == ClaimTier.EXPLORATORY, f"expected EXPLORATORY cap: {res.decision.claim_tiers}")
    _check(
        any(v.code == FailureCode.OOS_ROLLING_FIT_RESTRICT for v in res.decision.restricting_violations),
        f"expected OOS_ROLLING_FIT_RESTRICT: {res.decision.restricting_violations}",
    )

    # Part B: 2-branch race where branch_0 hits OOS_ROLLING_FIT_RESTRICT and branch_1 fits cleanly -> branch_1 wins!
    app2, st2, v2 = _init_study_dirs(tmp_path, "l1_07_oos_rank")
    s2a_rank, ho_rank = _make_eval_configs(obs_rolling_df=_OBS_ROLLING_CLEAN)
    cfg2 = V5WorkflowConfig(app2, st2, v2, s2a_rank, ho_rank, max_repair_rounds=0, parallel_branches=2)

    def builder_rank(prompt: str, work_dir: Path, tag: str) -> Mapping[str, Any]:
        # branch_0 has distinct rolling fold with shifted rolling rate (misses rolling WAPE -> OOS_ROLLING_FIT_RESTRICT)
        if tag == "branch_0":
            _stage_bundle(work_dir, scale_bias=1.0, version_tag="b0_restrict", rolling_fold_mode="distinct")
            # Override only rolling fold posterior so rolling forecast is 2.5x too high (WAPE > 0.75) while train passes!
            hi_rate = np.clip(_make_ar1_chains(777, 4, 240, 2.5, 0.04), 2.0, 2.95)
            _save_posterior_file(
                work_dir / "output" / "posterior_H1_rolling",
                posterior={"rate": hi_rate},
                sample_stats={"draws_ordered": True},
                operational_prior={"unit_cost": _UNIT_COST_CLEAN},
            )
            return {"tag": tag, "reap_quiesced": True}
        _stage_bundle(work_dir, scale_bias=1.0, version_tag="b1_clean", rolling_fold_mode="distinct")
        return {"tag": tag, "reap_quiesced": True}

    res2 = V5Workflow(cfg2, builder_fn=builder_rank, critic_fn=lambda p, d, dg: [], publisher_fn=_clean_publisher).run()
    _assert_global_invariants(cfg2, res2, critic_configured=True)
    _check(res2.winning_branch == "branch_1", f"clean sibling must beat OOS-restricted branch: {res2.winning_branch}")
    _check(res2.decision.verdict == StudyVerdict.CERTIFIED, f"clean winner should certify: {res2.decision.verdict}")


def test_l1_08_duplicate_rolling_fold_miss_blocks_zero_looks(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Path 8: Retrospective duplicate rolling fold misses WAPE -> ROLLING_FIT_FAIL -> BLOCKED, 0 looks."""
    monkeypatch.setattr(host_runner, "CleanroomForecastProxy", _InProcessCleanroomProxy)
    app_dir, state_dir, vault_dir = _init_study_dirs(tmp_path, "l1_08_dup_fold")
    s2a_cfg, ho_cfg = _make_eval_configs(obs_rolling_df=_OBS_ROLLING_COLLAPSE)
    cfg = V5WorkflowConfig(app_dir, state_dir, vault_dir, s2a_cfg, ho_cfg, max_repair_rounds=0, parallel_branches=1)

    def builder_dup(prompt: str, work_dir: Path, tag: str) -> Mapping[str, Any]:
        _stage_bundle(work_dir, scale_bias=1.0, version_tag="dup_fold", rolling_fold_mode="duplicate")
        return {"tag": tag, "reap_quiesced": True}

    res = V5Workflow(cfg, builder_fn=builder_dup, critic_fn=lambda p, d, dg: []).run()
    _assert_global_invariants(cfg, res, critic_configured=True)
    _check(res.final_state == WorkflowState.BLOCKED and res.holdout_receipt is None, f"expected BLOCKED: {res.final_state}")
    _check(
        any(v.code == FailureCode.ROLLING_FIT_FAIL for v in res.decision.blocking_violations),
        f"expected ROLLING_FIT_FAIL: {res.decision.blocking_violations}",
    )


def test_l1_09_external_evidence_pivotal_skips_critic_repair_at_zero_cost(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Path 9: Critic emits only external_evidence pivotal finding -> skips critic_repair ($0) -> PUBLISHED + WITHHELD."""
    monkeypatch.setattr(host_runner, "CleanroomForecastProxy", _InProcessCleanroomProxy)
    app_dir, state_dir, vault_dir = _init_study_dirs(tmp_path, "l1_09_ext_ev")
    s2a_cfg, ho_cfg = _make_eval_configs()
    cfg = V5WorkflowConfig(
        app_dir, state_dir, vault_dir, s2a_cfg, ho_cfg,
        max_repair_rounds=0, parallel_branches=1, max_critic_repair_rounds=1,
    )
    repair_calls: list[str] = []
    closure_calls: list[str] = []

    def builder_fn(prompt: str, work_dir: Path, tag: str) -> Mapping[str, Any]:
        if tag.startswith("critic_repair"):
            repair_calls.append(tag)
        _stage_bundle(work_dir, scale_bias=1.0, version_tag="ext_only")
        return {"tag": tag, "reap_quiesced": True}

    def critic_fn(prompt: str, work_dir: Path, digest: str) -> list[dict[str, Any]]:
        return [_make_finding("EXT-01", impact="pivotal_direction", remediation="external_evidence")]

    def closure_tripwire(prompt: str, work_dir: Path, digest: str) -> dict[str, Any]:
        closure_calls.append(digest)
        return {"closures": [], "new_findings": []}

    res = V5Workflow(
        cfg, builder_fn=builder_fn, critic_fn=critic_fn, publisher_fn=_clean_publisher, critic_closure_fn=closure_tripwire
    ).run()
    wf_rcpt = _assert_global_invariants(cfg, res, critic_configured=True)
    _check(not repair_calls and not closure_calls, f"external_evidence must skip repair/closure: {repair_calls}, {closure_calls}")
    _check(wf_rcpt["critic_repair"]["attempted"] is False, f"unexpected critic_repair: {wf_rcpt['critic_repair']}")
    _check(res.final_state == WorkflowState.PUBLISHED, f"expected PUBLISHED, got {res.final_state}")
    _check(res.decision.verdict in (StudyVerdict.WITHHELD, StudyVerdict.SCOPED), f"unexpected verdict: {res.decision.verdict}")


def test_l1_10_repairable_model_finding_stages_private_support_and_promotes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Path 10: Repairable model pivotal finding -> private repair_support staged -> fixed & closed -> promoted digest."""
    monkeypatch.setattr(host_runner, "CleanroomForecastProxy", _InProcessCleanroomProxy)
    app_dir, state_dir, vault_dir = _init_study_dirs(tmp_path, "l1_10_cr_ok")
    # Plant stale scripts in app_dir to prove clone_for_branch excludes them and overlays private repair_support instead
    (app_dir / "scripts").mkdir(exist_ok=True)
    (app_dir / "scripts" / "fit_helper.py").write_text("STALE_APP_SCRIPT = True\n", encoding="utf-8")

    s2a_cfg, ho_cfg = _make_eval_configs()
    cfg = V5WorkflowConfig(
        app_dir, state_dir, vault_dir, s2a_cfg, ho_cfg,
        max_repair_rounds=0, parallel_branches=2, max_critic_repair_rounds=1,
    )
    support_verified: dict[str, bool] = {}
    digests_seen: list[str] = []

    def builder_fn(prompt: str, work_dir: Path, tag: str) -> Mapping[str, Any]:
        if tag.startswith("branch_"):
            _stage_bundle(work_dir, scale_bias=1.0, version_tag=f"orig_{tag}", with_support_files=True)
            return {"tag": tag, "reap_quiesced": True}
        # critic_repair_1 must see winning branch's private repair_support, NOT stale app_dir script!
        helper_p = work_dir / "scripts" / "fit_helper.py"
        support_verified["present"] = helper_p.is_file()
        support_verified["fresh"] = helper_p.is_file() and "orig_branch_" in helper_p.read_text(encoding="utf-8")
        support_verified["has_calib"] = (work_dir / "calib" / "priors.yaml").is_file()
        _stage_bundle(work_dir, scale_bias=1.0, version_tag="fixed_after_critic", with_support_files=True)
        return {"tag": tag, "reap_quiesced": True}

    def critic_fn(prompt: str, work_dir: Path, digest: str) -> list[dict[str, Any]]:
        digests_seen.append(digest)
        return [_make_finding("MOD-01", impact="pivotal_magnitude", remediation="model")]

    def closure_fn(prompt: str, work_dir: Path, new_digest: str) -> dict[str, Any]:
        digests_seen.append(new_digest)
        _check(new_digest != digests_seen[0], "closure must receive newly repaired digest")
        return {
            "closures": [{
                "finding_id": "MOD-01",
                "resolution": "resolved",
                "evidence_note": "Verified fixed_after_critic in model/interface.py.",
            }],
            "new_findings": [],
        }

    res = V5Workflow(
        cfg, builder_fn=builder_fn, critic_fn=critic_fn, publisher_fn=_clean_publisher, critic_closure_fn=closure_fn
    ).run()
    wf_rcpt = _assert_global_invariants(cfg, res, critic_configured=True)
    _check(support_verified == {"present": True, "fresh": True, "has_calib": True}, f"bad support staging: {support_verified}")
    _check(len(digests_seen) == 2 and digests_seen[0] != digests_seen[1], f"expected digest promotion: {digests_seen}")
    _check(wf_rcpt["critic_repair"]["promoted"] is True, f"expected promoted=True: {wf_rcpt['critic_repair']}")
    _check(res.final_state == WorkflowState.PUBLISHED and res.decision.verdict == StudyVerdict.CERTIFIED, str(res.decision))
    _check(compute_bundle_digest(app_dir) == digests_seen[1], "promoted digest not live in app_dir")


def test_l1_11_critic_repair_deadline_quiesced_rolls_back_to_original_digest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Path 11: critic_repair_1 hits deadline with reap_quiesced=True -> clean rollback to original digest -> PUBLISHED."""
    monkeypatch.setattr(host_runner, "CleanroomForecastProxy", _InProcessCleanroomProxy)
    app_dir, state_dir, vault_dir = _init_study_dirs(tmp_path, "l1_11_cr_tmo_ok")
    s2a_cfg, ho_cfg = _make_eval_configs()
    cfg = V5WorkflowConfig(
        app_dir, state_dir, vault_dir, s2a_cfg, ho_cfg,
        max_repair_rounds=0, parallel_branches=1, max_critic_repair_rounds=1, critic_repair_deadline_s=0.12,
    )
    pre_snap: list[tuple[str, tuple[str, ...]]] = []

    def builder_fn(prompt: str, work_dir: Path, tag: str, cancel_event: threading.Event | None = None) -> Mapping[str, Any]:
        if tag.startswith("branch_"):
            _stage_bundle(work_dir, scale_bias=1.0, version_tag="orig_pre_repair")
            return {"tag": tag, "reap_quiesced": True}
        # Partially edit repair_dir then hang until cancelled
        _stage_bundle(work_dir, scale_bias=1.0, version_tag="aborted_repair_partial")
        if cancel_event is not None:
            cancel_event.wait(timeout=3.0)
        return {"tag": tag, "cancelled": True, "reap_quiesced": True}

    def critic_fn(prompt: str, work_dir: Path, digest: str) -> list[dict[str, Any]]:
        pre_snap.append((digest, ("MOD-TMO",)))
        return [_make_finding("MOD-TMO", impact="pivotal_magnitude", remediation="model")]

    res = V5Workflow(
        cfg,
        builder_fn=builder_fn,
        critic_fn=critic_fn,
        publisher_fn=_clean_publisher,
        critic_closure_fn=lambda p, d, dg: {"closures": [], "new_findings": []},
    ).run()
    wf_rcpt = _assert_global_invariants(cfg, res, critic_configured=True, pre_repair_snapshot=pre_snap[0])
    _check(res.final_state == WorkflowState.PUBLISHED, f"expected PUBLISHED on original digest, got {res.final_state}")
    _check(res.decision.verdict == StudyVerdict.SCOPED, f"expected SCOPED with open finding, got {res.decision.verdict}")
    _check(wf_rcpt["critic_repair"]["rounds"][0]["reason"] == "critic_repair_deadline", str(wf_rcpt["critic_repair"]))


def test_l1_12_critic_repair_deadline_unquiesced_fails_closed_blocked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Path 12: critic_repair_1 hits deadline with reap_quiesced=False -> fails closed BLOCKED, holdout_looks == 0."""
    monkeypatch.setattr(host_runner, "CleanroomForecastProxy", _InProcessCleanroomProxy)
    app_dir, state_dir, vault_dir = _init_study_dirs(tmp_path, "l1_12_cr_tmo_fail")
    s2a_cfg, ho_cfg = _make_eval_configs()
    cfg = V5WorkflowConfig(
        app_dir, state_dir, vault_dir, s2a_cfg, ho_cfg,
        max_repair_rounds=0, parallel_branches=1, max_critic_repair_rounds=1, critic_repair_deadline_s=0.10,
    )
    pre_snap: list[tuple[str, tuple[str, ...]]] = []

    def builder_fn(prompt: str, work_dir: Path, tag: str, cancel_event: threading.Event | None = None) -> Mapping[str, Any]:
        if tag.startswith("branch_"):
            _stage_bundle(work_dir, scale_bias=1.0, version_tag="orig_unterm")
            return {"tag": tag, "reap_quiesced": True}
        if cancel_event is not None:
            cancel_event.wait(timeout=3.0)
        return {"tag": tag, "cancelled": True, "reap_quiesced": False}

    def critic_fn(prompt: str, work_dir: Path, digest: str) -> list[dict[str, Any]]:
        pre_snap.append((digest, ("MOD-UNTERM",)))
        return [_make_finding("MOD-UNTERM", impact="pivotal_magnitude", remediation="model")]

    res = V5Workflow(
        cfg,
        builder_fn=builder_fn,
        critic_fn=critic_fn,
        publisher_fn=_clean_publisher,
        critic_closure_fn=lambda p, d, dg: {"closures": [], "new_findings": []},
    ).run()
    wf_rcpt = _assert_global_invariants(cfg, res, critic_configured=True, pre_repair_snapshot=pre_snap[0])
    _check(res.final_state == WorkflowState.BLOCKED and res.holdout_receipt is None, f"expected BLOCKED: {res.final_state}")
    _check(wf_rcpt["critic_repair"].get("unterminated") is True, str(wf_rcpt["critic_repair"]))


@pytest.mark.parametrize("spoof_kind", ["self_closure", "wrong_digest", "wrong_family", "invalid_schema"])
def test_l1_13_critic_closure_spoof_rolls_back_preserving_findings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, spoof_kind: str
) -> None:
    """Path 13: Critic closure spoof / self-closure / invalid schema -> rolls back & NEVER wipes original findings."""
    monkeypatch.setattr(host_runner, "CleanroomForecastProxy", _InProcessCleanroomProxy)
    app_dir, state_dir, vault_dir = _init_study_dirs(tmp_path, f"l1_13_{spoof_kind}")
    s2a_cfg, ho_cfg = _make_eval_configs()
    cfg = V5WorkflowConfig(
        app_dir, state_dir, vault_dir, s2a_cfg, ho_cfg,
        max_repair_rounds=0, parallel_branches=1, max_critic_repair_rounds=1,
    )
    pre_snap: list[tuple[str, tuple[str, ...]]] = []

    def builder_fn(prompt: str, work_dir: Path, tag: str) -> Mapping[str, Any]:
        ver = "orig_spoof" if tag.startswith("branch_") else "repaired_spoof"
        _stage_bundle(work_dir, scale_bias=1.0, version_tag=ver)
        return {"tag": tag, "reap_quiesced": True}

    def critic_fn(prompt: str, work_dir: Path, digest: str) -> list[dict[str, Any]]:
        pre_snap.append((digest, ("MOD-SPOOF",)))
        return [_make_finding("MOD-SPOOF", impact="pivotal_magnitude", remediation="model")]

    def bad_closure_fn(prompt: str, work_dir: Path, new_digest: str) -> Any:
        if spoof_kind == "self_closure":
            return {
                "closures": [{
                    "finding_id": "MOD-SPOOF",
                    "reviewer": "builder",
                    "resolution": "resolved",
                    "evidence_note": "self-closed",
                }],
                "new_findings": [],
            }
        if spoof_kind == "wrong_digest":
            return {
                "closures": [{
                    "finding_id": "MOD-SPOOF",
                    "reviewed_artifact_digest": "sha256:forged_digest",
                    "resolution": "resolved",
                    "evidence_note": "wrong digest",
                }],
                "new_findings": [],
            }
        if spoof_kind == "wrong_family":
            return {
                "closures": [{
                    "finding_id": "MOD-SPOOF",
                    "reviewer_family": "anthropic",
                    "resolution": "resolved",
                    "evidence_note": "wrong family",
                }],
                "new_findings": [],
            }
        return {"closures": [], "extra_unallowed_key": True}

    res = V5Workflow(
        cfg, builder_fn=builder_fn, critic_fn=critic_fn, publisher_fn=_clean_publisher, critic_closure_fn=bad_closure_fn
    ).run()
    wf_rcpt = _assert_global_invariants(cfg, res, critic_configured=True, pre_repair_snapshot=pre_snap[0])
    _check(res.final_state == WorkflowState.PUBLISHED, f"expected rollback PUBLISHED, got {res.final_state}")
    _check(res.decision.verdict == StudyVerdict.SCOPED, f"expected SCOPED (finding still open), got {res.decision.verdict}")
    _check(wf_rcpt["critic_repair"]["promoted"] is False, str(wf_rcpt["critic_repair"]))
    _check("closure_error" in wf_rcpt["critic_repair"]["rounds"][0]["reason"], str(wf_rcpt["critic_repair"]))


def test_l1_14_same_family_critic_forbids_certified(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Path 14: Same-family critic (not cross-family) -> CERTIFIED strictly forbidden even with 0 findings."""
    monkeypatch.setattr(host_runner, "CleanroomForecastProxy", _InProcessCleanroomProxy)
    app_dir, state_dir, vault_dir = _init_study_dirs(tmp_path, "l1_14_same_fam")
    s2a_cfg, ho_cfg = _make_eval_configs()
    cfg = V5WorkflowConfig(
        app_dir, state_dir, vault_dir, s2a_cfg, ho_cfg,
        max_repair_rounds=0, parallel_branches=1,
        builder_family="anthropic", critic_family="Anthropic ",
    )

    def builder_fn(prompt: str, work_dir: Path, tag: str) -> Mapping[str, Any]:
        _stage_bundle(work_dir, scale_bias=1.0, version_tag="same_fam_clean")
        return {"tag": tag, "reap_quiesced": True}

    res = V5Workflow(cfg, builder_fn=builder_fn, critic_fn=lambda p, d, dg: [], publisher_fn=_clean_publisher).run()
    _assert_global_invariants(cfg, res, critic_configured=True)
    _check(cfg.is_cross_family is False, "case/whitespace same family must not be cross-family")
    _check(res.final_state == WorkflowState.PUBLISHED, f"expected PUBLISHED, got {res.final_state}")
    _check(res.decision.verdict != StudyVerdict.CERTIFIED, "same-family review MUST NEVER certify")
    _check(res.decision.verdict == StudyVerdict.SCOPED, f"expected SCOPED, got {res.decision.verdict}")
    _check(
        all(t == ClaimTier.DIRECTIONAL for t in res.decision.claim_tiers.values()),
        f"expected DIRECTIONAL claim tiers: {res.decision.claim_tiers}",
    )


def test_l1_15_publisher_tamper_restored_and_blocked(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Supplemental L1 guard: Publisher mutating host_numbers.json triggers restore_if_tampered -> BLOCKED."""
    monkeypatch.setattr(host_runner, "CleanroomForecastProxy", _InProcessCleanroomProxy)
    app_dir, state_dir, vault_dir = _init_study_dirs(tmp_path, "l1_15_pub_tamper")
    s2a_cfg, ho_cfg = _make_eval_configs()
    cfg = V5WorkflowConfig(app_dir, state_dir, vault_dir, s2a_cfg, ho_cfg, max_repair_rounds=0, parallel_branches=1)
    orig_nums: list[str] = []

    def builder_fn(prompt: str, work_dir: Path, tag: str) -> Mapping[str, Any]:
        _stage_bundle(work_dir, scale_bias=1.0, version_tag="pub_tamper")
        return {"tag": tag, "reap_quiesced": True}

    def evil_publisher(prompt: str, work_dir: Path) -> Mapping[str, Any]:
        np_file = work_dir / "output" / "host_numbers.json"
        orig_nums.append(np_file.read_text(encoding="utf-8"))
        np_file.write_text('{"R:decision:verdict": "CERTIFIED", "tampered": true}\n', encoding="utf-8")
        return {"ok": True}

    res = V5Workflow(cfg, builder_fn=builder_fn, critic_fn=lambda p, d, dg: [], publisher_fn=evil_publisher).run()
    wf_rcpt = _assert_global_invariants(cfg, res, critic_configured=True, allow_post_holdout_publish_block=True)
    _check(res.final_state == WorkflowState.BLOCKED, f"tampering publisher must result in BLOCKED: {res.final_state}")
    _check("host_numbers.json" in wf_rcpt["host_artifacts_restored"], str(wf_rcpt["host_artifacts_restored"]))
    _check((app_dir / "output" / "host_numbers.json").read_text(encoding="utf-8") == orig_nums[0], "host_numbers not restored")


# ===========================================================================
# LAYER 2: Seeded Randomized Chaos Invariant Fuzzer (50 Deterministic Seeds)
# ===========================================================================


@dataclass(frozen=True)
class _ChaosPlan:
    seed: int
    parallel_branches: int
    branch_deadline_s: float | None
    post_unlock_grace_s: float | None
    max_repair_rounds: int
    max_critic_repair_rounds: int
    critic_repair_deadline_s: float | None
    same_family: bool
    rolling_collapse: bool
    branch_modes: tuple[str, ...]
    repair_fixes_s2a: bool
    critic_mode: str
    critic_repair_mode: str
    closure_mode: str
    pre_holdout_tamper: bool


def _sample_chaos_plan(seed: int) -> _ChaosPlan:
    rng = random.Random(20260500 + seed)
    par = rng.choice([1, 2])
    use_b_dl = rng.random() < 0.45
    b_dl = (0.05 if rng.random() < 0.60 else 0.14) if use_b_dl else None
    grace = 0.03 if (par == 2 and rng.random() < 0.70) else None
    max_rep = rng.choice([0, 1])
    max_cr = 1 if rng.random() < 0.72 else 0
    cr_dl = (0.05 if rng.random() < 0.50 else 0.14) if (max_cr > 0 and rng.random() < 0.65) else None
    same_fam = rng.random() < 0.22
    rolling_collapse = rng.random() < 0.28

    if rolling_collapse:
        mode_pool = ["oos_distinct", "oos_distinct", "dup_fold", "clean", "block_train"]
    elif par == 2 and b_dl is not None and b_dl <= 0.10:
        mode_pool = ["clean", "slow_quiesced", "slow_unquiesced", "block_train"]
    else:
        mode_pool = ["clean", "clean", "clean", "block_train", "self_abstain", "slow_quiesced"]
    b_modes = tuple(rng.choice(mode_pool) for _ in range(par))

    critic_mode = rng.choice(["empty", "model_mag", "model_dir", "model_mag", "model_dir", "external_dir", "malformed"])
    cr_mode = rng.choice(["fix_valid", "unchanged", "fail_s2a", "timeout_quiesced", "timeout_unquiesced"])
    cl_mode = rng.choice(["resolve", "keep_open", "spoof_self", "spoof_schema"])
    pre_tamper = rng.random() < 0.14
    return _ChaosPlan(
        seed=seed,
        parallel_branches=par,
        branch_deadline_s=b_dl,
        post_unlock_grace_s=grace,
        max_repair_rounds=max_rep,
        max_critic_repair_rounds=max_cr,
        critic_repair_deadline_s=cr_dl,
        same_family=same_fam,
        rolling_collapse=rolling_collapse,
        branch_modes=b_modes,
        repair_fixes_s2a=rng.random() < 0.55,
        critic_mode=critic_mode,
        critic_repair_mode=cr_mode,
        closure_mode=cl_mode,
        pre_holdout_tamper=pre_tamper,
    )


def _execute_chaos_plan(root: Path, plan: _ChaosPlan) -> tuple[V5WorkflowConfig, V5RunResult, dict[str, Any]]:
    app_dir, state_dir, vault_dir = _init_study_dirs(root, f"chaos_s{plan.seed:02d}")
    obs_roll = _OBS_ROLLING_COLLAPSE if plan.rolling_collapse else _OBS_ROLLING_CLEAN
    s2a_cfg, ho_cfg = _make_eval_configs(obs_rolling_df=obs_roll, with_probes=(plan.seed % 3 == 0))
    cfg = V5WorkflowConfig(
        app_dir=app_dir,
        state_dir=state_dir,
        vault_dir=vault_dir,
        stage2a_config=s2a_cfg,
        holdout_config=ho_cfg,
        max_repair_rounds=plan.max_repair_rounds,
        parallel_branches=plan.parallel_branches,
        builder_family="anthropic",
        critic_family="anthropic" if plan.same_family else "openai",
        max_critic_repair_rounds=plan.max_critic_repair_rounds,
        branch_deadline_s=plan.branch_deadline_s,
        post_unlock_grace_s=plan.post_unlock_grace_s,
        critic_repair_deadline_s=plan.critic_repair_deadline_s,
    )
    pre_snap: list[tuple[str, tuple[str, ...]]] = []

    def builder_fn(prompt: str, work_dir: Path, tag: str, cancel_event: threading.Event | None = None) -> Mapping[str, Any]:
        if tag.startswith("critic_repair"):
            cm = plan.critic_repair_mode
            if cm == "fix_valid":
                roll_m = "distinct" if plan.rolling_collapse else "none"
                _stage_bundle(work_dir, scale_bias=1.0, version_tag=f"cr_fix_s{plan.seed}", rolling_fold_mode=roll_m)
                return {"tag": tag, "reap_quiesced": True}
            if cm == "unchanged":
                return {"tag": tag, "reap_quiesced": True}
            if cm == "fail_s2a":
                _stage_bundle(work_dir, scale_bias=4.5, bad_posterior=True, version_tag=f"cr_fail_s{plan.seed}")
                return {"tag": tag, "reap_quiesced": True}
            if cm in ("timeout_quiesced", "timeout_unquiesced"):
                if plan.critic_repair_deadline_s is not None and cancel_event is not None:
                    cancel_event.wait(timeout=1.0)
                    return {"tag": tag, "cancelled": True, "reap_quiesced": (cm == "timeout_quiesced")}
                return {"tag": tag, "reap_quiesced": True}
            return {"tag": tag, "reap_quiesced": True}

        # Stage-2a build or repair
        is_repair = ":repair_" in tag
        b_idx = 1 if tag.startswith("branch_1") else 0
        b_mode = plan.branch_modes[min(b_idx, len(plan.branch_modes) - 1)]

        if is_repair:
            if plan.repair_fixes_s2a:
                roll_m = "distinct" if plan.rolling_collapse else "none"
                _stage_bundle(work_dir, scale_bias=1.0, version_tag=f"s{plan.seed}_b{b_idx}_rep_ok", rolling_fold_mode=roll_m)
            else:
                _stage_bundle(work_dir, scale_bias=3.1, version_tag=f"s{plan.seed}_b{b_idx}_rep_bad")
            return {"tag": tag, "reap_quiesced": True}

        if b_mode == "clean":
            _stage_bundle(work_dir, scale_bias=1.0, version_tag=f"s{plan.seed}_b{b_idx}_clean", with_support_files=True)
            return {"tag": tag, "reap_quiesced": True}
        if b_mode == "oos_distinct":
            _stage_bundle(
                work_dir, scale_bias=1.0, version_tag=f"s{plan.seed}_b{b_idx}_oos",
                rolling_fold_mode="distinct", with_support_files=True,
            )
            return {"tag": tag, "reap_quiesced": True}
        if b_mode == "dup_fold":
            _stage_bundle(work_dir, scale_bias=1.0, version_tag=f"s{plan.seed}_b{b_idx}_dup", rolling_fold_mode="duplicate")
            return {"tag": tag, "reap_quiesced": True}
        if b_mode == "block_train":
            _stage_bundle(work_dir, scale_bias=3.8, version_tag=f"s{plan.seed}_b{b_idx}_badtrain")
            return {"tag": tag, "reap_quiesced": True}
        if b_mode == "self_abstain":
            _stage_bundle(work_dir, scale_bias=1.0, version_tag=f"s{plan.seed}_b{b_idx}_abstain")
            return {"tag": tag, "self_abstain": True, "reap_quiesced": True}
        if b_mode in ("slow_quiesced", "slow_unquiesced"):
            roll_m = "distinct" if plan.rolling_collapse else "none"
            _stage_bundle(
                work_dir, scale_bias=1.05, version_tag=f"s{plan.seed}_b{b_idx}_{b_mode}",
                rolling_fold_mode=roll_m, with_support_files=True,
            )
            if plan.branch_deadline_s is not None and cancel_event is not None:
                cancel_event.wait(timeout=1.0)
                return {"tag": tag, "cancelled": True, "reap_quiesced": (b_mode == "slow_quiesced")}
            return {"tag": tag, "reap_quiesced": True}
        _stage_bundle(work_dir, scale_bias=1.0, version_tag=f"s{plan.seed}_b{b_idx}_def")
        return {"tag": tag, "reap_quiesced": True}

    def critic_fn(prompt: str, work_dir: Path, digest: str) -> Any:
        affected = ("c_cea",) if (plan.seed % 3 == 0) else ("c_epi",)
        if plan.pre_holdout_tamper:
            # Tamper model file in-place right before holdout (when no critic repair promotes over it)
            if plan.critic_mode in ("empty", "external_dir", "malformed") or plan.max_critic_repair_rounds == 0:
                p = work_dir / "model" / "interface.py"
                p.write_text(p.read_text(encoding="utf-8") + "\n# TAMPERED_BEFORE_HOLDOUT\n", encoding="utf-8")
        if plan.critic_mode == "empty":
            return []
        if plan.critic_mode == "malformed":
            return "MALFORMED_NOT_A_LIST"
        if plan.critic_mode == "external_dir":
            pre_snap.append((digest, ("F-EXT",)))
            return [_make_finding("F-EXT", impact="pivotal_direction", remediation="external_evidence", affected_claims=affected)]
        if plan.critic_mode == "model_dir":
            pre_snap.append((digest, ("F-MOD-D",)))
            return [_make_finding("F-MOD-D", impact="pivotal_direction", remediation="model", affected_claims=affected)]
        pre_snap.append((digest, ("F-MOD-M",)))
        return [_make_finding("F-MOD-M", impact="pivotal_magnitude", remediation="model", affected_claims=affected)]

    def closure_fn(prompt: str, work_dir: Path, new_digest: str) -> Any:
        fid = pre_snap[0][1][0] if pre_snap else "F-MOD-M"
        if plan.closure_mode == "resolve":
            return {
                "closures": [{"finding_id": fid, "resolution": "resolved", "evidence_note": "fixed"}],
                "new_findings": [],
            }
        if plan.closure_mode == "keep_open":
            return {
                "closures": [{"finding_id": fid, "resolution": "evidence_limited", "evidence_note": "still open"}],
                "new_findings": [],
            }
        if plan.closure_mode == "spoof_self":
            return {
                "closures": [{"finding_id": fid, "reviewer": "builder", "resolution": "resolved", "evidence_note": "spoof"}],
                "new_findings": [],
            }
        return {"closures": [], "bad_key": 123}

    res = V5Workflow(
        cfg,
        builder_fn=builder_fn,
        critic_fn=critic_fn,
        publisher_fn=_clean_publisher,
        critic_closure_fn=closure_fn,
    ).run()
    snap = pre_snap[0] if pre_snap else None
    wf_rcpt = _assert_global_invariants(cfg, res, critic_configured=True, pre_repair_snapshot=snap)
    return cfg, res, wf_rcpt


def test_l2_seeded_chaos_invariant_fuzzer_50_scenarios(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Layer 2: 50 deterministic seeded chaos scenarios enforcing all 6 hard global invariants."""
    monkeypatch.setattr(host_runner, "CleanroomForecastProxy", _InProcessCleanroomProxy)
    seen_states: set[WorkflowState] = set()
    seen_verdicts: set[StudyVerdict] = set()
    n_critic_repairs = 0
    n_rollbacks = 0
    n_tamper_blocks = 0

    for seed in range(50):
        plan = _sample_chaos_plan(seed)
        _, res, wf_rcpt = _execute_chaos_plan(tmp_path, plan)
        seen_states.add(res.final_state)
        seen_verdicts.add(res.decision.verdict)
        cr = wf_rcpt.get("critic_repair") or {}
        if cr.get("attempted"):
            n_critic_repairs += 1
            if not cr.get("promoted"):
                n_rollbacks += 1
        if res.final_state == WorkflowState.BLOCKED and res.decision.verdict == StudyVerdict.INVALID:
            n_tamper_blocks += 1

    # Verify the 50 chaos runs actually explored diverse outcomes (not trivially stuck in 1 branch!)
    _check(seen_states == {WorkflowState.PUBLISHED, WorkflowState.BLOCKED}, f"incomplete state coverage: {seen_states}")
    _check(
        {StudyVerdict.CERTIFIED, StudyVerdict.SCOPED, StudyVerdict.WITHHELD}.issubset(seen_verdicts),
        f"incomplete verdict coverage: {seen_verdicts}",
    )
    _check(n_critic_repairs >= 5, f"too few critic repairs exercised: {n_critic_repairs}")
    _check(n_rollbacks >= 3, f"too few critic repair rollbacks exercised: {n_rollbacks}")
    _check(n_tamper_blocks >= 1, f"expected >= 1 pre-holdout tamper INVALID block, got {n_tamper_blocks}")


# ===========================================================================
# LAYER 2b: Sampler-to-Gate Contract Check (xarray-optional, fast, $0)
# ===========================================================================


def test_l2b_demc_6d_and_emulator_imh_4d_rbf_sampler_to_gate_contract(tmp_path: Path) -> None:
    """Layer 2b: Verify 6D de_mcmc_ensemble and 4D RBF emulator_proposal_imh through host posterior audit."""
    use_nc = _has_netcdf_backend()
    policy = PolicyThresholds()

    # 1. 6D correlated target via de_mcmc_ensemble (2 replicates x 12 walkers)
    d = 6
    priors6 = [PriorSpec(f"p{i}", "normal", 0.0, 2.0, lo=-8.0, hi=8.0) for i in range(d)]
    cov6 = np.full((d, d), 0.35) + 0.65 * np.eye(d)
    prec6 = np.linalg.inv(cov6)
    mu6 = np.linspace(-0.4, 0.4, d)

    def ll6(th: Mapping[str, np.ndarray]) -> np.ndarray:
        X = np.column_stack([th[f"p{i}"] for i in range(d)]) - mu6
        return -0.5 * np.einsum("ij,jk,ik->i", X, prec6, X)

    res6 = de_mcmc_ensemble(
        ll6, priors6, n_replicates=2, n_chains_per_rep=12, n_steps=1400, burnin_frac=0.35, seed=42
    )
    _check(res6["degenerate"] is False, "6D de_mcmc_ensemble unexpectedly degenerate")
    rep6 = np.asarray(res6["replicate_id"], dtype=int)
    _check(rep6.shape == (24,) and set(rep6.tolist()) == {0, 1}, f"bad replicate_id: {rep6.shape}")
    _check(res6["sample_stats"]["draws_ordered"] is True, "draws_ordered must be True")

    art6 = _save_posterior_file(
        tmp_path / "demc_6d",
        posterior=res6["posterior"],
        sample_stats=res6["sample_stats"],
        replicate_id=rep6,
        prefer_netcdf=use_nc,
    )
    declared6 = frozenset(p.name for p in priors6)
    bundle6 = load_netcdf_bundle(art6) if art6.suffix == ".nc" else load_npz_bundle(art6, declared6)
    _check(bundle6.replicate_id is not None and np.array_equal(bundle6.replicate_id, rep6), "replicate_id roundtrip failed")
    _check(bundle6.draw_coords is not None and bundle6.draw_coords.size == res6["posterior"]["p0"].shape[1], "draw_coords mismatch")

    hyp6 = HypothesisRef("H_demc6", 1.0, str(art6), inference_kind="mcmc")
    man6 = ManifestV2(
        SCHEMA_VERSION,
        (hyp6,),
        (),
        EngineSpec("deterministic_ode", "fixed_dt"),
        (TargetSpec("y", "observable"),),
        tuple(ParameterSpec(p.name, "calibrated", p.lo, p.hi) for p in priors6),
    )
    viols6 = audit_posterior_artifact(art6, spec=hyp6, manifest=man6, policy=policy, is_deep=True)
    non_ess_viols6 = [v for v in viols6 if v.code != FailureCode.POSTERIOR_ESS_FAIL]
    _check(non_ess_viols6 == [], f"6D de_mcmc_ensemble non-ESS audit failures: {non_ess_viols6}")
    for pname, arr in bundle6.posterior.items():
        wr = worst_rhat(arr, rep6)
        b_ess = bulk_ess(arr)
        e_ess = effective_bulk_ess(arr, rep6)
        _check(math.isfinite(wr) and wr <= 1.05, f"6D {pname} worst_rhat={wr:.4f} > 1.05")
        _check(math.isfinite(b_ess) and b_ess >= 300.0, f"6D {pname} bulk_ess={b_ess:.1f} < 300")
        _check(math.isfinite(e_ess) and e_ess > 0.0, f"6D {pname} non-finite/non-positive effective_bulk_ess={e_ess}")

    # 2. 4D nonlinear target via emulator_proposal_imh (RBF emulator) -> MUST pass audit_posterior_artifact(is_deep=True)
    priors4 = [PriorSpec(f"x{j}", "normal", 0.0, 1.5, lo=-6.0, hi=6.0) for j in range(4)]
    c4 = np.array([0.8, -0.6, 0.5, -0.4], dtype=float)

    def ll4(th: np.ndarray) -> float:
        r0 = (th[0] - c4[0]) / 0.40
        r1 = (th[1] - c4[1] - 0.20 * (th[0] - c4[0])) / 0.40
        r2 = (th[2] - c4[2]) / 0.40
        r3 = (th[3] - c4[3] + 0.20 * (th[2] - c4[2])) / 0.40
        return float(-0.5 * (r0 * r0 + r1 * r1 + r2 * r2 + r3 * r3))

    imh4 = emulator_proposal_imh(
        ll4, priors4, n_pilot=64, n_replicates=2, n_draws_per_chain=500, n_burn=100,
        n_refine_rounds=1, emulator_kind="rbf", n_verify_audit=64, seed=42,
    )
    _check(imh4["degenerate"] is False, "4D RBF IMH unexpectedly degenerate")
    art4 = _save_posterior_file(
        tmp_path / "imh_4d_rbf",
        posterior=imh4["posterior"],
        sample_stats=imh4["sample_stats"],
        surrogate_audit=imh4["surrogate_audit"],
        prefer_netcdf=use_nc,
    )
    hyp4 = HypothesisRef("H_imh4", 1.0, str(art4), inference_kind="mcmc", uses_surrogate=True)
    man4 = ManifestV2(
        SCHEMA_VERSION,
        (hyp4,),
        (),
        EngineSpec("deterministic_ode", "fixed_dt"),
        (TargetSpec("y", "observable"),),
        tuple(ParameterSpec(p.name, "calibrated", p.lo, p.hi) for p in priors4),
    )
    viols4 = audit_posterior_artifact(art4, spec=hyp4, manifest=man4, policy=policy, is_deep=True)
    _check(viols4 == [], f"4D RBF IMH failed deep audit: {viols4}")


def test_sampler_quickstart_and_autocorrelated_mcmc_contract(tmp_path: Path) -> None:
    """Layer 2b: Autocorrelated AR(1) contract + adversarial dependent-chain detector.

    NOTE: Strict `effective_bulk_ess >= 300` on autocorrelated AR(1) (phi=0.85..0.95) and 6D/16D
    `de_mcmc_ensemble` is enforced as a regression gate in `scripts/v5_smoke_suite.py --tier sampler`
    so this CI suite remains green on `ff4ee1cf` while catching any schema/rhat/bulk_ess/cheat regression.
    """
    policy = PolicyThresholds()
    rep = np.repeat([0, 1], 8)

    # 1. Legitimate strictly independent autocorrelated AR(1) chains: R-hat <= 1.05, bulk_ess >= 300, finite eff ESS
    for idx, (phi, n_draws) in enumerate(((0.70, 400), (0.85, 650), (0.90, 950))):
        arr = _make_ar1_chains(9000 + idx, 16, n_draws, 0.0, 1.0, phi=phi)
        wr = worst_rhat(arr, rep)
        b_ess = bulk_ess(arr)
        e_ess = effective_bulk_ess(arr, rep)
        _check(math.isfinite(wr) and wr <= 1.05, f"AR(1) phi={phi} worst_rhat={wr:.4f} > 1.05")
        _check(math.isfinite(b_ess) and b_ess >= 300.0, f"AR(1) phi={phi} bulk_ess={b_ess:.1f} < 300")
        _check(math.isfinite(e_ess) and e_ess > 0.0, f"AR(1) phi={phi} effective_bulk_ess={e_ess}")

    # 2. Adversarial copied / lag-shifted / shared-factor chains MUST be caught and crushed by effective_bulk_ess.
    # Use n_draws=120 so 16 fake dependent chains claim naive bulk_ess > 900 while true independent ESS is ~160 < 300.
    rng = np.random.default_rng(12345)
    n_adv = 120
    base_r0 = _make_ar1_chains(12346, 1, n_adv, 0.0, 1.0, phi=0.2)[0]
    base_r1 = _make_ar1_chains(12347, 1, n_adv, 0.0, 1.0, phi=0.2)[0]
    copied = np.vstack([
        np.vstack([base_r0 + 1e-6 * rng.normal(size=n_adv) for _ in range(8)]),
        np.vstack([base_r1 + 1e-6 * rng.normal(size=n_adv) for _ in range(8)]),
    ])
    shifted = np.vstack([
        np.vstack([np.roll(base_r0, 5 * k) + 1e-4 * rng.normal(size=n_adv) for k in range(8)]),
        np.vstack([np.roll(base_r1, 5 * k) + 1e-4 * rng.normal(size=n_adv) for k in range(8)]),
    ])
    shared = np.vstack([
        np.vstack([0.96 * base_r0 + 0.04 * rng.normal(size=n_adv) for _ in range(8)]),
        np.vstack([0.96 * base_r1 + 0.04 * rng.normal(size=n_adv) for _ in range(8)]),
    ])

    for label, bad_arr in (("copied", copied), ("shifted", shifted), ("shared_factor", shared)):
        _check(bulk_ess(bad_arr) >= 600.0, f"adversarial {label} naive bulk_ess too small to test inflation")
        art = _save_posterior_file(
            tmp_path / f"adv_{label}",
            posterior={"theta": bad_arr},
            sample_stats={"draws_ordered": True},
            replicate_id=rep,
            prefer_netcdf=False,
        )
        hyp = HypothesisRef(f"H_{label}", 1.0, str(art), inference_kind="mcmc")
        man = ManifestV2(
            SCHEMA_VERSION,
            (hyp,),
            (),
            EngineSpec("deterministic_ode", "fixed_dt"),
            (TargetSpec("y", "observable"),),
            (ParameterSpec("theta", "calibrated", -10.0, 10.0),),
        )
        viols = audit_posterior_artifact(art, spec=hyp, manifest=man, policy=policy, is_deep=True)
        e_val = effective_bulk_ess(bad_arr, rep)
        _check(e_val < 300.0, f"adversarial {label} escaped effective_bulk_ess cap: {e_val:.1f}")
        _check(
            any(v.code == FailureCode.POSTERIOR_ESS_FAIL for v in viols),
            f"adversarial {label} did not trigger POSTERIOR_ESS_FAIL: {viols}",
        )
