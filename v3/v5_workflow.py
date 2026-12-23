"""Layer-5 clean Option II+ v5 workflow state machine and parallel tournament.

Coordinates Stage-2a build/repair (single or bounded parallel branches with straggler
protection), digest-bound cross-family critic review with bounded conditional pre-holdout
repair/closure, host-only sealed holdout evaluation, and host-rendered outputs. Zero domain literals.
"""
from __future__ import annotations

import dataclasses
import shutil
import threading
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from v3.adapters._proc import accepts_kwarg
from v3.decide import ExperimentEvidence, StudyDecision, decide
from v3.error_codes import CheckState, FailureCode, PolicyThresholds, StudyVerdict, Violation
from v3.host_brief import (
    compose_build_prompt as _compose_build_prompt,
    compose_critic_closure_prompt as _compose_critic_closure_prompt,
    compose_critic_prompt as _compose_critic_prompt,
    compose_critic_repair_prompt as _compose_critic_repair_prompt,
    compose_publish_prompt as _compose_publish_prompt,
    compose_repair_prompt as _compose_repair_prompt,
    get_field as _get_field,
    overlay_repair_support,
    rank_key_json as _rank_key_json,
    receipt_to_dict as _receipt_to_dict,
    run_builder_with_deadline,
    short_err as _short_err,
    snapshot_repair_support,
    validate_opt_timeout as _validate_opt_timeout,
    write_json_nofollow as _write_json,
)
from v3.host_cleanroom import compute_bundle_digest, decision_to_dict
from v3.host_ledger import (
    check_pre_holdout_repair_allowed,
    clone_for_branch,
    merge_critic_closure,
    parse_critic_findings,
    promote_branch,
    render_brief_checked,
    render_host_numbers,
    render_publication_brief,
    repairable_pivotal_findings,
    restore_if_tampered,
    restore_repair_tx,
    salvage_timed_out_branches,
    snapshot_files,
    snapshot_repair_tx,
    verify_dir_isolation,
)
from v3.lib.sprint_coordinator import (
    compute_v5_rank_key as _compute_rank_key,
    critic_repair_regressed as _critic_repair_regressed,
    progress_signature as _progress_signature,
)
from v3.schema import ReviewFinding, ReviewLedger, SchemaError

CriticClosureFn = Callable[[str, Path, str], Mapping[str, Any]]
_INIT_OPT_KEYS = frozenset({"policy", "critic_closure_fn"})


class WorkflowState(str, Enum):
    """Explicit state machine phases for an Option II+ v5 study run."""

    INIT = "INIT"
    SEALED = "SEALED"
    STAGE2A_BUILD = "STAGE2A_BUILD"
    HOST_STAGE2A_EVAL = "HOST_STAGE2A_EVAL"
    CRITIC_REVIEW = "CRITIC_REVIEW"
    COMMITTED = "COMMITTED"
    HOST_HOLDOUT_EVAL = "HOST_HOLDOUT_EVAL"
    PUBLISHED = "PUBLISHED"
    BLOCKED = "BLOCKED"


@dataclass(frozen=True)
class V5WorkflowConfig:
    """Immutable configuration for V5Workflow execution.

    Timing note: when `branch_deadline_s` is set without `post_unlock_grace_s`, parallel
    branches do not cut off early after the first unlock and wait up to `branch_deadline_s`.
    Set both to cut off straggler siblings promptly once any branch unlocks Stage-2a.
    """

    app_dir: Path
    state_dir: Path
    vault_dir: Path
    stage2a_config: Any
    holdout_config: Any
    max_repair_rounds: int = 2
    parallel_branches: int = 1
    builder_family: str = "anthropic"
    critic_family: str = "openai"
    is_deep: bool = True
    max_critic_repair_rounds: int = 1
    branch_deadline_s: float | None = None
    post_unlock_grace_s: float | None = None
    critic_repair_deadline_s: float | None = None

    def __post_init__(self) -> None:
        for k in ("app_dir", "state_dir", "vault_dir"):
            object.__setattr__(self, k, Path(getattr(self, k)))
        if isinstance(self.parallel_branches, bool) or not (1 <= self.parallel_branches <= 3):
            raise ValueError(f"parallel_branches must be in 1..3, got {self.parallel_branches!r}")
        for k in ("max_repair_rounds", "max_critic_repair_rounds"):
            v = getattr(self, k)
            if isinstance(v, bool) or v < 0:
                raise ValueError(f"{k} must be >= 0, got {v!r}")
        for k, az in (("branch_deadline_s", False), ("post_unlock_grace_s", True), ("critic_repair_deadline_s", False)):
            object.__setattr__(self, k, _validate_opt_timeout(getattr(self, k), k, allow_zero=az))
        for k in ("builder_family", "critic_family"):
            v = getattr(self, k)
            if not isinstance(v, str) or not v.strip():
                raise ValueError(f"{k} must be a non-empty string")
        if not isinstance(self.is_deep, bool):
            raise TypeError("is_deep must be a strict bool")

    @property
    def is_cross_family(self) -> bool:
        """True only when critic and builder belong to distinct model families."""
        return self.builder_family.strip().lower() != self.critic_family.strip().lower()


@dataclass(frozen=True)
class BranchCandidateResult:
    """Result and deterministic rank key for one Stage-2a candidate branch."""

    branch_id: str
    work_dir: Path
    receipt: Any
    rank_key: tuple[int, int, int, int, int, float]


@dataclass(frozen=True)
class V5RunResult:
    """Structured final output returned by V5Workflow.run()."""

    final_state: WorkflowState
    winning_branch: str | None
    stage2a_receipt: Any
    holdout_receipt: Any
    decision: StudyDecision
    review_ledger: ReviewLedger
    host_numbers_path: str | None
    transitions: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        """Serialize workflow result to JSON-compatible primitives."""
        return {
            "final_state": self.final_state.value,
            "winning_branch": self.winning_branch,
            "stage2a_receipt": _receipt_to_dict(self.stage2a_receipt),
            "holdout_receipt": _receipt_to_dict(self.holdout_receipt),
            "decision": decision_to_dict(self.decision),
            "review_ledger": self.review_ledger.to_dict(),
            "host_numbers_path": self.host_numbers_path,
            "transitions": list(self.transitions),
        }


def _default_stage2a_evaluator(app_dir: Path, config: Any, *, policy: PolicyThresholds | None = None) -> Any:
    from v3.host_runner import evaluate_stage2a_bundle

    return evaluate_stage2a_bundle(app_dir, config, policy=policy)


def _default_holdout_evaluator(
    app_dir: Path, vault_dir: Path, ledger_path: Path, config: Any, *, policy: PolicyThresholds | None = None
) -> Any:
    from v3.host_runner import evaluate_sealed_holdout_and_scenarios

    return evaluate_sealed_holdout_and_scenarios(app_dir, vault_dir, ledger_path, config, policy=policy)


def _is_cancelled(ev: threading.Event | None) -> bool:
    return ev is not None and ev.is_set()


def _write_host_decision(app_dir, decision, committed_digest, final_state, *, review_ledger=None):
    from v3.lib.v5_audit_helpers import summarize_review_closures

    payload: dict[str, Any] = {
        "schema_version": 2, "committed_digest": committed_digest,
        "final_state": final_state.value, **decision_to_dict(decision),
    }
    rev_status = summarize_review_closures(review_ledger, committed_digest)
    if rev_status:
        payload["review_findings_status"] = rev_status
    return _write_json(Path(app_dir) / "output" / "host_decision.json", payload)


def _replace_fields(cfg: Any, candidates: Mapping[str, Any]) -> Any:
    fnames = {f.name for f in dataclasses.fields(cfg)}
    updates = {k: v for k, v in candidates.items() if k in fnames}
    return dataclasses.replace(cfg, **updates) if updates else cfg


def _with_stage2a_opts(cfg, vault_dir, state_dir, self_abstain, holdout_csv=None, app_dir=None):
    if not dataclasses.is_dataclass(cfg):
        return cfg
    from v3.lib.v5_audit_helpers import build_stage2a_forbidden_roots

    forb, r_forb = build_stage2a_forbidden_roots(
        tuple(getattr(cfg, "forbidden_roots", ()) or ()),
        tuple(getattr(cfg, "rolling_forbidden_roots", ()) or ()),
        vault_dir=vault_dir, state_dir=state_dir, holdout_csv=holdout_csv, app_dir=app_dir,
    )
    cands = {"forbidden_roots": forb, "rolling_forbidden_roots": r_forb, **({"self_abstain": True} if self_abstain else {})}
    return _replace_fields(cfg, cands)


def _update_holdout_config(cfg, ledger, has_cross_family, *, s2a_receipt, committed_digest):
    if not dataclasses.is_dataclass(cfg):
        raise TypeError(f"holdout_config must be a dataclass, got {type(cfg).__name__}")
    cands = {
        "review_ledger": ledger, "has_cross_family_review": has_cross_family,
        "stage2a_receipt": s2a_receipt, **({"expected_digest": committed_digest} if committed_digest else {}),
    }
    return _replace_fields(cfg, cands)


def _has_self_abstain(receipt, build_meta):
    if isinstance(build_meta, Mapping) and bool(build_meta.get("self_abstain", False)):
        return True
    viols = tuple(getattr(receipt, "violations", ()) or ()) + tuple(receipt.decision.blocking_violations)
    return any(v.code == FailureCode.SELF_DECLARED_NOT_READY for v in viols)


def _timeout_blocked_candidate(cfg: V5WorkflowConfig, policy: PolicyThresholds | None) -> BranchCandidateResult:
    from v3.host_runner import Stage2aEvalReceipt

    pol = policy if policy is not None else PolicyThresholds()
    viol = Violation(
        FailureCode.UNVERIFIED_REQUIRED_INVARIANT, CheckState.UNVERIFIED, "stage2a:branch_deadline",
        detail="all parallel Stage-2a branches exceeded branch_deadline_s",
    )
    claim_ids = tuple(_get_field(cfg.stage2a_config, "claim_ids", ()) or ())
    pol_ids = tuple(_get_field(cfg.stage2a_config, "policy_claim_ids", ()) or ())
    ev = ExperimentEvidence(claim_ids, pol_ids, "invalid:branch_timeout", cfg.is_deep)
    rcpt = Stage2aEvalReceipt(
        False, "invalid:branch_timeout", decide(pol, ev, [viol]), (viol,),
        {"all_passed": False, "hypotheses": {}}, {}, {}, {"ran": False, "levers": {}}, {},
    )
    return BranchCandidateResult("none", cfg.app_dir, rcpt, _compute_rank_key(rcpt))


class V5Workflow:
    """Clean Option II+ v5 workflow orchestrator with parallel Stage-2a tournament."""

    def __init__(
        self,
        config: V5WorkflowConfig,
        builder_fn: Callable[..., Mapping[str, Any]],
        critic_fn: Callable[..., Sequence[Mapping[str, Any]]] | None = None,
        publisher_fn: Callable[..., Mapping[str, Any]] | None = None,
        stage2a_evaluator: Callable[..., Any] | None = None,
        holdout_evaluator: Callable[..., Any] | None = None,
        **opts: Any,
    ) -> None:
        unknown = sorted(k for k in opts if k not in _INIT_OPT_KEYS)
        if unknown:
            raise TypeError(f"V5Workflow.__init__() got unexpected keyword argument(s): {unknown}")
        self._cfg = config
        self._builder_fn = builder_fn
        self._critic_fn = critic_fn
        self._critic_closure_fn: Callable[..., Mapping[str, Any]] | None = opts.get("critic_closure_fn")
        self._publisher_fn = publisher_fn
        self._stage2a_eval = stage2a_evaluator or _default_stage2a_evaluator
        self._holdout_eval = holdout_evaluator or _default_holdout_evaluator
        self._policy: PolicyThresholds | None = opts.get("policy")
        self._transitions: list[str] = []

    def _record(self, state: WorkflowState) -> None:
        self._transitions.append(state.value)

    def _write_s2a(self, rel: str | Path, rcpt: Any) -> Path:
        return _write_json(self._cfg.state_dir / rel, _receipt_to_dict(rcpt) or {})

    def _eval_stage2a(self, work_dir: Path, meta: Mapping[str, Any] | None) -> Any:
        abstained = isinstance(meta, Mapping) and bool(meta.get("self_abstain", False))
        h_csv = _get_field(self._cfg.holdout_config, "holdout_csv_path")
        s2a_cfg = _with_stage2a_opts(
            self._cfg.stage2a_config, self._cfg.vault_dir, self._cfg.state_dir, abstained, h_csv, app_dir=self._cfg.app_dir
        )
        return self._stage2a_eval(work_dir, s2a_cfg, policy=self._policy)

    def _call_builder(
        self,
        prompt: str,
        work_dir: Path,
        tag: str,
        cancel_event: threading.Event | None = None,
    ) -> Mapping[str, Any]:
        if accepts_kwarg(self._builder_fn, "cancel_event"):
            return self._builder_fn(prompt, work_dir, tag, cancel_event=cancel_event)
        return self._builder_fn(prompt, work_dir, tag)

    def _call_tracked(self, branch_id: str, prompt: str, work_dir: Path, tag: str, cancel_event, q_map):
        prev = True if q_map is None else q_map.get(branch_id, True)
        if q_map is not None:
            q_map[branch_id] = False
        meta = self._call_builder(prompt, work_dir, tag, cancel_event)
        if q_map is not None:
            q_map[branch_id] = prev and isinstance(meta, Mapping) and meta.get("reap_quiesced") is True
        return meta

    def _build_and_eval_step(self, branch_id, work_dir, prompt, tag, record_transitions, cancel_event, q_map):
        if record_transitions:
            self._record(WorkflowState.STAGE2A_BUILD)
        meta = self._call_tracked(branch_id, prompt, work_dir, tag, cancel_event, q_map)
        if _is_cancelled(cancel_event):
            return None, None
        if isinstance(meta, Mapping) and meta.get("reap_quiesced") is False:
            raise RuntimeError(f"Branch {branch_id} ({tag}) failed process quiescence verification")
        if record_transitions:
            self._record(WorkflowState.HOST_STAGE2A_EVAL)
        return meta, self._eval_stage2a(work_dir, meta)

    def _run_single_branch(self, branch_id: str, work_dir: Path, *, record_transitions: bool, cancel_event=None, q_map=None):
        if _is_cancelled(cancel_event):
            return None
        meta, receipt = self._build_and_eval_step(
            branch_id, work_dir, _compose_build_prompt(work_dir, branch_id, self._cfg.branch_deadline_s),
            branch_id, record_transitions, cancel_event, q_map,
        )
        if receipt is None:
            return None
        for r_idx in range(1, self._cfg.max_repair_rounds + 1):
            if _is_cancelled(cancel_event) or receipt.decision.stage2a_unlock_allowed or _has_self_abstain(receipt, meta):
                break
            prev_sig = _progress_signature(receipt)
            meta, receipt = self._build_and_eval_step(
                branch_id, work_dir, _compose_repair_prompt(work_dir, r_idx, receipt),
                f"{branch_id}:repair_{r_idx}", record_transitions, cancel_event, q_map,
            )
            if receipt is None:
                return None
            if _progress_signature(receipt) == prev_sig:
                break
        if _is_cancelled(cancel_event):
            return None
        self._write_s2a(Path("branches") / branch_id / "stage2a_receipt.json", receipt)
        return BranchCandidateResult(branch_id, work_dir, receipt, _compute_rank_key(receipt))

    @staticmethod
    def _drain_done(done, fut_map, candidates, errors) -> bool:
        unlocked = False
        for fut in done:
            try:
                cand = fut.result()
            except Exception as exc:
                errors[fut_map[fut]] = _short_err(exc)
                continue
            if cand is None:
                continue
            candidates.append(cand)
            if cand.receipt.decision.stage2a_unlock_allowed:
                unlocked = True
        return unlocked

    @staticmethod
    def _cancel_pending(pending, cancel_event, fut_map, has_cancel: bool, q_map: Mapping[str, bool]) -> list[str]:
        if not pending:
            return []
        cancel_event.set()
        done_c, _ = wait(pending, timeout=8.0 if has_cancel else 0.05)
        return sorted(
            fut_map[f] for f in done_c if not f.cancelled() and f.exception() is None and q_map.get(fut_map[f]) is True
        )

    def _collect_parallel_branches(self, branch_specs):
        if self._cfg.branch_deadline_s is not None and self._cfg.post_unlock_grace_s is None and len(branch_specs) > 1:
            print("[v5] note: branch_deadline_s set without post_unlock_grace_s", flush=True)
        cancel_event = threading.Event()
        q_map = {bid: True for bid, _ in branch_specs}
        pool = ThreadPoolExecutor(max_workers=len(branch_specs))
        fut_map = {
            pool.submit(
                self._run_single_branch, bid, bdir, record_transitions=False, cancel_event=cancel_event, q_map=q_map
            ): bid
            for bid, bdir in branch_specs
        }
        pending, candidates, errors, term_tmo = set(fut_map), [], {}, []
        hard_dl = (time.monotonic() + self._cfg.branch_deadline_s) if self._cfg.branch_deadline_s is not None else None
        grace_dl = None
        try:
            while pending:
                dls = [d for d in (hard_dl, grace_dl) if d is not None]
                timeout = (min(dls) - time.monotonic()) if dls else None
                if timeout is not None and timeout <= 0.0:
                    break
                done, pending = wait(pending, timeout=timeout, return_when=FIRST_COMPLETED)
                if not done:
                    break
                if self._drain_done(done, fut_map, candidates, errors) and grace_dl is None:
                    if self._cfg.post_unlock_grace_s is not None:
                        grace_dl = time.monotonic() + self._cfg.post_unlock_grace_s
        finally:
            ready_now = {f for f in pending if f.done()}
            if ready_now:
                pending -= ready_now
                self._drain_done(ready_now, fut_map, candidates, errors)
            term_tmo = self._cancel_pending(
                pending, cancel_event, fut_map, accepts_kwarg(self._builder_fn, "cancel_event"), q_map
            )
            pool.shutdown(wait=False, cancel_futures=True)
        return candidates, sorted(fut_map[f] for f in pending), term_tmo, errors

    def _promote_and_verify(self, src_dir: Path, expected_digest: str) -> None:
        promote_branch(src_dir, self._cfg.app_dir)
        if self._stage2a_eval is _default_stage2a_evaluator:
            promoted_digest = compute_bundle_digest(self._cfg.app_dir)
            if promoted_digest != expected_digest:
                raise SchemaError(f"Promoted bundle digest {promoted_digest} != expected digest {expected_digest}")

    def _try_salvage_timed_out(self, branch_specs, timed_out, terminated_ids):
        rescued, remaining = salvage_timed_out_branches(
            branch_specs, timed_out, terminated_ids, self._eval_stage2a, self._cfg.state_dir
        )
        cands, s_ids = [], set()
        for bid, snap_dir, rcpt in rescued:
            self._write_s2a(Path("branches") / bid / "stage2a_receipt.json", rcpt)
            cands.append(BranchCandidateResult(bid, snap_dir, rcpt, _compute_rank_key(rcpt)))
            s_ids.add(bid)
        return cands, remaining, s_ids

    def _build_branch_summary(self, candidates, salvaged_ids, timed_out, errors):
        summary = [
            {**self._branch_summary_row(c), **({"status": "salvaged_after_timeout"} if c.branch_id in salvaged_ids else {})}
            for c in sorted(candidates, key=lambda c: (c.rank_key, c.branch_id))
        ]
        failed = [(b, "timed_out") for b in timed_out] + [(b, f"error: {m}") for b, m in sorted(errors.items())]
        summary.extend({"branch_id": b, "rank_key": None, "unlock_allowed": False, "status": st} for b, st in failed)
        return summary

    def _run_parallel_stage2a(self, k_branches):
        self._record(WorkflowState.STAGE2A_BUILD)
        branch_specs = [(f"branch_{i}", self._cfg.state_dir / "branches" / f"branch_{i}") for i in range(k_branches)]
        for _, bdir in branch_specs:
            clone_for_branch(self._cfg.app_dir, bdir, self._cfg.state_dir)
        candidates, timed_out, term_tmo, errors = self._collect_parallel_branches(branch_specs)
        salvaged_ids = set()
        if timed_out and not any(c.receipt.decision.stage2a_unlock_allowed for c in candidates):
            s_cands, timed_out, salvaged_ids = self._try_salvage_timed_out(branch_specs, timed_out, term_tmo)
            candidates.extend(s_cands)
        self._record(WorkflowState.HOST_STAGE2A_EVAL)
        summary = self._build_branch_summary(candidates, salvaged_ids, timed_out, errors)
        if not candidates:
            if errors and not timed_out:
                raise RuntimeError(f"All Stage-2a branches failed: {errors}")
            return _timeout_blocked_candidate(self._cfg, self._policy), summary
        candidates.sort(key=lambda c: (c.rank_key, c.branch_id))
        winner = candidates[0]
        if winner.receipt.decision.stage2a_unlock_allowed:
            self._promote_and_verify(winner.work_dir, winner.receipt.committed_digest)
            src_sup = self._cfg.state_dir / "branches" / winner.branch_id
            snapshot_repair_support(src_sup if src_sup.is_dir() else winner.work_dir, self._cfg.state_dir, winner.receipt.committed_digest)
        return winner, summary

    def _run_stage2a_stage(self) -> tuple[BranchCandidateResult, list[dict[str, Any]]]:
        k_branches = self._cfg.parallel_branches
        if k_branches == 1 and self._cfg.branch_deadline_s is None:
            cand = self._run_single_branch("branch_0", self._cfg.app_dir, record_transitions=True)
            if cand is None:
                raise RuntimeError("Single Stage-2a branch cancelled unexpectedly")
            if cand.receipt.decision.stage2a_unlock_allowed:
                snapshot_repair_support(self._cfg.app_dir, self._cfg.state_dir, cand.receipt.committed_digest)
            return cand, [self._branch_summary_row(cand)]
        return self._run_parallel_stage2a(k_branches)

    @staticmethod
    def _branch_summary_row(cand: BranchCandidateResult) -> dict[str, Any]:
        return {
            "branch_id": cand.branch_id, "rank_key": _rank_key_json(cand.rank_key),
            "unlock_allowed": bool(cand.receipt.decision.stage2a_unlock_allowed),
        }

    def _critic_fail(self, err: str) -> tuple[ReviewLedger, bool, str]:
        ledger = ReviewLedger()
        _write_json(self._cfg.state_dir / "review_ledger.json", ledger.to_dict())
        return ledger, False, err

    def _run_critic_stage(self, committed_digest: str, s2a_path: Path) -> tuple[ReviewLedger, bool, str | None]:
        self._record(WorkflowState.CRITIC_REVIEW)
        if self._critic_fn is None:
            ledger, _, _ = self._critic_fail("")
            return ledger, False, None
        claim_ids = tuple(_get_field(self._cfg.holdout_config, "claim_ids", ()) or ())
        prompt = _compose_critic_prompt(self._cfg.app_dir, committed_digest, claim_ids, s2a_path)
        try:
            raw = self._critic_fn(prompt, self._cfg.app_dir, committed_digest)
            ledger = parse_critic_findings(raw, committed_digest=committed_digest, critic_family=self._cfg.critic_family)
        except SchemaError as exc:
            if "artifact_digest" in str(exc):
                raise
            return self._critic_fail(str(exc))
        except Exception as exc:
            return self._critic_fail(str(exc))
        _write_json(self._cfg.state_dir / "review_ledger.json", ledger.to_dict())
        return ledger, self._cfg.is_cross_family, None

    def _commit_repair_tx(
        self,
        r_idx: int,
        repair_dir: Path,
        receipt_b: Any,
        digest_b: str,
        merged: ReviewLedger,
    ) -> tuple[Any | None, str | None, ReviewLedger | None, dict[str, Any]]:
        tx_bak = self._cfg.state_dir / f".repair_tx_{r_idx}_bak"
        snapshot_repair_tx(self._cfg.app_dir, self._cfg.state_dir, tx_bak)
        keep_bak = False
        try:
            self._promote_and_verify(repair_dir, digest_b)
            self._write_s2a("stage2a_receipt.json", receipt_b)
            _write_json(self._cfg.state_dir / "review_ledger.json", merged.to_dict())
            snapshot_repair_support(repair_dir, self._cfg.state_dir, digest_b)
            return receipt_b, digest_b, merged, {"round": r_idx, "promoted": True, "new_digest": digest_b}
        except Exception as exc:
            try:
                restore_repair_tx(self._cfg.app_dir, self._cfg.state_dir, tx_bak)
            except Exception:
                keep_bak = True
                raise
            return None, None, None, {"round": r_idx, "promoted": False, "reason": f"promotion_rollback:{type(exc).__name__}"}
        finally:
            if not keep_bak:
                shutil.rmtree(tx_bak, ignore_errors=True)

    def _run_repair_closure(
        self, r_idx: int, repair_dir: Path, digests: tuple[str, str], cur_ledger: ReviewLedger, receipt_b: Any
    ) -> tuple[ReviewLedger | None, str | None]:
        cur_digest, digest_b = digests
        s2a_b_path = self._write_s2a(f"stage2a_receipt_repair_{r_idx}.json", receipt_b)
        claim_ids = tuple(_get_field(self._cfg.holdout_config, "claim_ids", ()) or ())
        cl_prompt = _compose_critic_closure_prompt(
            repair_dir, (cur_digest, digest_b), s2a_b_path, cur_ledger.open_findings(cur_digest), claim_ids
        )
        if self._critic_closure_fn is None:
            return None, "missing_critic_closure_fn"
        try:
            raw_cl = self._critic_closure_fn(cl_prompt, repair_dir, digest_b)
            merged = merge_critic_closure(
                raw_cl, ledger_a=cur_ledger, committed_digest=digest_b, critic_family=self._cfg.critic_family
            )
            return merged, None
        except Exception as exc:
            return None, f"closure_error: {_short_err(exc)}"

    @staticmethod
    def _repair_fail(r_idx, reason, **extra):
        return None, None, None, {"round": r_idx, "promoted": False, "reason": reason, **extra}

    def _run_critic_repair_build(self, r_idx, cur_digest, repairable, prior_rejection_reason=None):
        repair_dir = self._cfg.state_dir / f"critic_repair_{r_idx}"
        clone_for_branch(
            self._cfg.app_dir, repair_dir, self._cfg.state_dir, exclude_roots=("scripts", "calib", "analysis")
        )
        sup_dir = self._cfg.state_dir / "repair_support" / cur_digest.replace(":", "_")
        staged_sup = overlay_repair_support(sup_dir, repair_dir, anchor_dir=self._cfg.state_dir)
        dl_s = self._cfg.critic_repair_deadline_s
        prompt = _compose_critic_repair_prompt(
            repair_dir, r_idx, repairable, dl_s,
            has_support=bool(staged_sup),
            prior_rejection_reason=prior_rejection_reason,
        )
        try:
            meta, timed_out, terminated = run_builder_with_deadline(
                self._call_builder, prompt, repair_dir, f"critic_repair_{r_idx}", dl_s,
                has_cancel=accepts_kwarg(self._builder_fn, "cancel_event"),
            )
            if timed_out:
                why = "critic_repair_deadline" if terminated else "critic_repair_unterminated"
                return self._repair_fail(r_idx, why, terminated=terminated)
            return repair_dir, self._eval_stage2a(repair_dir, meta)
        except Exception as exc:
            return self._repair_fail(r_idx, f"builder_or_eval_error: {_short_err(exc)}")

    def _run_one_critic_repair(
        self,
        r_idx: int,
        cur_receipt: Any,
        cur_digest: str,
        cur_ledger: ReviewLedger,
        repairable: Sequence[ReviewFinding],
        *,
        prior_rejection_reason: str | None = None,
    ) -> tuple[Any | None, str | None, ReviewLedger | None, dict[str, Any]]:
        built = self._run_critic_repair_build(
            r_idx, cur_digest, repairable, prior_rejection_reason=prior_rejection_reason
        )
        if len(built) == 4:
            return built
        repair_dir, receipt_b = built
        digest_b = str(getattr(receipt_b, "committed_digest", ""))
        if not receipt_b.decision.stage2a_unlock_allowed or not digest_b or digest_b == cur_digest:
            return self._repair_fail(r_idx, "unlock_denied" if not receipt_b.decision.stage2a_unlock_allowed else "digest_unchanged")
        if (reg_why := _critic_repair_regressed(cur_receipt, receipt_b)) is not None:
            return self._repair_fail(r_idx, reg_why, rejected_on_regression=True)
        merged, err_reason = self._run_repair_closure(r_idx, repair_dir, (cur_digest, digest_b), cur_ledger, receipt_b)
        if merged is None:
            return self._repair_fail(r_idx, err_reason or "closure_error")
        return self._commit_repair_tx(r_idx, repair_dir, receipt_b, digest_b, merged)

    def _maybe_run_critic_repair(
        self,
        s2a_receipt: Any,
        committed_digest: str,
        ledger: ReviewLedger,
        has_cross_family: bool,
    ) -> tuple[Any, str, ReviewLedger, dict[str, Any]]:
        info: dict[str, Any] = {"attempted": False, "promoted": False, "rounds": []}
        ok_pre, skip_reason = check_pre_holdout_repair_allowed(self._cfg.state_dir / "holdout_ledger.json")
        if not ok_pre:
            info["skipped_reason"] = skip_reason
            return s2a_receipt, committed_digest, ledger, info
        if self._cfg.max_critic_repair_rounds < 1 or self._critic_closure_fn is None or not has_cross_family:
            return s2a_receipt, committed_digest, ledger, info
        cur_r, cur_d, cur_l = s2a_receipt, committed_digest, ledger
        prior_reg_reason: str | None = None
        for r_idx in range(1, self._cfg.max_critic_repair_rounds + 1):
            repairable = repairable_pivotal_findings(cur_l, cur_d)
            if not repairable:
                break
            info["attempted"] = True
            next_r, next_d, next_l, r_rec = self._run_one_critic_repair(
                r_idx, cur_r, cur_d, cur_l, repairable, prior_rejection_reason=prior_reg_reason
            )
            info["rounds"].append(r_rec)
            if r_rec.get("terminated") is False:
                info["unterminated"] = True
            if next_r is None or next_d is None or next_l is None:
                if r_rec.get("rejected_on_regression") is True and r_idx < self._cfg.max_critic_repair_rounds:
                    prior_reg_reason = str(r_rec.get("reason") or "")
                    continue
                break
            cur_r, cur_d, cur_l = next_r, next_d, next_l
            prior_reg_reason = None
            info["promoted"] = True
        return cur_r, cur_d, cur_l, info

    def _write_workflow_receipt(
        self,
        result: V5RunResult,
        branch_summary: list[dict[str, Any]],
        restored: list[str],
        extras: Mapping[str, Any] | None = None,
    ) -> None:
        ex = extras or {}
        payload = {
            **result.to_dict(), "is_deep": self._cfg.is_deep,
            "builder_family": self._cfg.builder_family, "critic_family": self._cfg.critic_family,
            "branch_candidates": branch_summary, "host_artifacts_restored": restored,
            "critic_error": ex.get("critic_error"),
            "critic_repair": ex.get("critic_repair"),
            "brief_render": ex.get("brief_render"),
        }
        _write_json(self._cfg.state_dir / "v5_workflow_receipt.json", payload)

    def _finalize_blocked(
        self,
        winner: BranchCandidateResult,
        branch_summary: list[dict[str, Any]],
        committed_digest: str,
        *,
        holdout_receipt: Any = None,
        ledger: ReviewLedger | None = None,
        extras: Mapping[str, Any] | None = None,
    ) -> V5RunResult:
        self._record(WorkflowState.BLOCKED)
        dec = holdout_receipt.decision if holdout_receipt is not None else winner.receipt.decision
        _write_host_decision(self._cfg.app_dir, dec, committed_digest, WorkflowState.BLOCKED, review_ledger=ledger)
        blocked = V5RunResult(
            final_state=WorkflowState.BLOCKED, winning_branch=winner.branch_id,
            stage2a_receipt=winner.receipt, holdout_receipt=holdout_receipt, decision=dec,
            review_ledger=ledger or ReviewLedger(), host_numbers_path=None, transitions=tuple(self._transitions),
        )
        self._write_workflow_receipt(blocked, branch_summary, [], extras)
        return blocked

    @staticmethod
    def _empty_brief_err(out_dir, brief_render, attempt):
        bp = out_dir / "publication_brief.md"
        has_txt = bp.is_file() and not bp.is_symlink() and bool(bp.read_text(encoding="utf-8").strip())
        if attempt == 1 and not (brief_render and brief_render.get("render_ok") and has_txt):
            return "brief_render: missing or empty brief after retry"
        return "brief_render: empty brief" if (brief_render is not None and not has_txt) else None

    def _publish_outputs(self, holdout_receipt: Any, review_ledger: ReviewLedger | None = None):
        out_dir, committed_digest = self._cfg.app_dir / "output", str(holdout_receipt.committed_digest)
        decision_path = _write_host_decision(
            self._cfg.app_dir, holdout_receipt.decision, committed_digest, WorkflowState.HOST_HOLDOUT_EVAL,
            review_ledger=review_ledger,
        )
        numbers_path = render_host_numbers(self._cfg.app_dir, holdout_receipt)
        snapshots = snapshot_files([decision_path, numbers_path, out_dir / "host_holdout_receipt.json", out_dir / "scenarios.csv"])
        pub_p = _compose_publish_prompt(self._cfg.app_dir, numbers_path, decision_path)
        restored, pub_err, brief_render, render_err = [], None, None, None
        for attempt in range(2):
            if self._publisher_fn is not None:
                p = pub_p if attempt == 0 else f"{pub_p}\nFix ONLY these brief token errors in output/publication_brief.md: {render_err}\n"
                try:
                    self._publisher_fn(p, self._cfg.app_dir)
                except Exception as exc:
                    pub_err = str(exc) or type(exc).__name__
                finally:
                    restored = restore_if_tampered(snapshots)
            brief_render, render_err = render_brief_checked(out_dir, numbers_path)
            if not render_err and not pub_err and not restored:
                render_err = self._empty_brief_err(out_dir, brief_render, attempt)
            tok_err = bool(
                brief_render
                and (brief_render.get("unmatched_tokens") or brief_render.get("malformed_tokens"))
            )
            if not tok_err or pub_err or restored or self._publisher_fn is None:
                break
        combined_err = pub_err or render_err
        final_st = WorkflowState.BLOCKED if (restored or combined_err) else WorkflowState.PUBLISHED
        _write_host_decision(self._cfg.app_dir, holdout_receipt.decision, committed_digest, final_st, review_ledger=review_ledger)
        return numbers_path, restored, combined_err, brief_render, final_st

    def _run_holdout_and_publish(self, winner, branch_summary, committed_digest, ledger, meta) -> V5RunResult:
        has_cf, critic_err, repair_info = meta
        self._record(WorkflowState.HOST_HOLDOUT_EVAL)
        updated_cfg = _update_holdout_config(
            self._cfg.holdout_config, ledger, has_cf, s2a_receipt=winner.receipt, committed_digest=committed_digest
        )
        ho = self._holdout_eval(
            self._cfg.app_dir, self._cfg.vault_dir, self._cfg.state_dir / "holdout_ledger.json",
            updated_cfg, policy=self._policy,
        )
        if ho.decision.verdict == StudyVerdict.INVALID:
            return self._finalize_blocked(
                winner, branch_summary, committed_digest, holdout_receipt=ho, ledger=ledger,
                extras={"critic_error": critic_err, "critic_repair": repair_info},
            )
        nums, restored, pub_err, brief_render, final_st = self._publish_outputs(ho, ledger)
        self._record(final_st)
        res = V5RunResult(
            final_st, winner.branch_id, winner.receipt, ho, ho.decision, ledger, str(nums), tuple(self._transitions)
        )
        self._write_workflow_receipt(
            res, branch_summary, restored,
            {"critic_error": critic_err or pub_err, "critic_repair": repair_info, "brief_render": brief_render},
        )
        return res

    def run(self) -> V5RunResult:
        """Execute the clean v5 state machine end-to-end."""
        self._transitions = []
        self._record(WorkflowState.INIT)
        verify_dir_isolation(self._cfg.app_dir, self._cfg.state_dir, self._cfg.vault_dir)
        for d in (self._cfg.app_dir, self._cfg.state_dir):
            d.mkdir(parents=True, exist_ok=True)
        self._record(WorkflowState.SEALED)

        winner, branch_summary = self._run_stage2a_stage()
        s2a_receipt = winner.receipt
        committed_digest = str(getattr(s2a_receipt, "committed_digest", ""))
        if not s2a_receipt.decision.stage2a_unlock_allowed:
            return self._finalize_blocked(winner, branch_summary, committed_digest)

        self._record(WorkflowState.COMMITTED)
        s2a_path = self._write_s2a("stage2a_receipt.json", s2a_receipt)
        ledger, has_cf, critic_err = self._run_critic_stage(committed_digest, s2a_path)
        s2a_receipt, committed_digest, ledger, repair_info = self._maybe_run_critic_repair(
            s2a_receipt, committed_digest, ledger, has_cf
        )
        winner = dataclasses.replace(winner, receipt=s2a_receipt)
        if repair_info.get("unterminated"):
            return self._finalize_blocked(
                winner, branch_summary, committed_digest, ledger=ledger,
                extras={"critic_error": critic_err or "critic_repair_unterminated", "critic_repair": repair_info},
            )
        return self._run_holdout_and_publish(winner, branch_summary, committed_digest, ledger, (has_cf, critic_err, repair_info))


__all__ = [
    "BranchCandidateResult",
    "CriticClosureFn",
    "V5RunResult",
    "V5Workflow",
    "V5WorkflowConfig",
    "WorkflowState",
    "render_host_numbers",
    "render_publication_brief",
]
