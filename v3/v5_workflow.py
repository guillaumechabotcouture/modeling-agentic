"""Layer-5 clean Option II+ v5 workflow state machine and parallel tournament.

Coordinates Stage-2a build/repair (single or bounded parallel branches with straggler
protection), digest-bound cross-family critic review with bounded conditional pre-holdout
repair/closure, host-only sealed holdout evaluation, and host-rendered outputs. Zero domain literals.
"""
from __future__ import annotations

import dataclasses
import json
import math
import shutil
import threading
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Mapping, Sequence

from v3.adapters._proc import accepts_kwarg
from v3.decide import ExperimentEvidence, StudyDecision, decide
from v3.error_codes import CheckState, FailureCode, PolicyThresholds, StudyVerdict, Violation
from v3.host_cleanroom import compute_bundle_digest, decision_to_dict, viol_to_dict, write_json_atomic
from v3.host_ledger import (
    check_pre_holdout_repair_allowed,
    clone_for_branch,
    extract_wape,
    merge_critic_closure,
    parse_critic_findings,
    promote_branch,
    render_brief_checked,
    render_host_numbers,
    render_publication_brief,
    repairable_pivotal_findings,
    restore_if_tampered,
    restore_repair_tx,
    snapshot_files,
    snapshot_repair_tx,
    verify_dir_isolation,
)
from v3.prompts.v5_templates import (
    V5_CRITIC_CLOSURE_PROMPT,
    V5_CRITIC_REPAIR_PROMPT,
    V5_CROSS_FAMILY_CRITIC_PROMPT,
    V5_STAGE2A_BUILD_PROMPT,
    V5_STAGE2A_REPAIR_PROMPT,
    V5_STAGE5_PUBLISH_PROMPT,
)
from v3.schema import ReviewFinding, ReviewLedger, SchemaError

if TYPE_CHECKING:
    from v3.host_runner import (
        HoldoutEvalConfig,
        HostEvalReceipt,
        Stage2aEvalConfig,
        Stage2aEvalReceipt,
    )

BuilderFn = Callable[[str, Path, str], Mapping[str, Any]]
CriticFn = Callable[[str, Path, str], Sequence[Mapping[str, Any]]]
CriticClosureFn = Callable[[str, Path, str], Mapping[str, Any]]
PublisherFn = Callable[[str, Path], Mapping[str, Any]]
Stage2aEvaluatorFn = Callable[..., Any]
HoldoutEvaluatorFn = Callable[..., Any]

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


def _validate_opt_timeout(val: float | None, name: str, *, allow_zero: bool = False) -> float | None:
    if val is None:
        return None
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"{name} must be None or a finite number, got {val!r}")
    fv = float(val)
    if not math.isfinite(fv) or (fv < 0.0 if allow_zero else fv <= 0.0):
        cmp_s = ">= 0" if allow_zero else "> 0"
        raise ValueError(f"{name} must be finite {cmp_s}, got {val!r}")
    return fv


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
    stage2a_config: Stage2aEvalConfig
    holdout_config: HoldoutEvalConfig
    max_repair_rounds: int = 2
    parallel_branches: int = 1
    builder_family: str = "anthropic"
    critic_family: str = "openai"
    is_deep: bool = True
    max_critic_repair_rounds: int = 1
    branch_deadline_s: float | None = None
    post_unlock_grace_s: float | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "app_dir", Path(self.app_dir))
        object.__setattr__(self, "state_dir", Path(self.state_dir))
        object.__setattr__(self, "vault_dir", Path(self.vault_dir))
        if isinstance(self.parallel_branches, bool) or not (1 <= self.parallel_branches <= 3):
            raise ValueError(f"parallel_branches must be in 1..3, got {self.parallel_branches!r}")
        if isinstance(self.max_repair_rounds, bool) or self.max_repair_rounds < 0:
            raise ValueError(f"max_repair_rounds must be >= 0, got {self.max_repair_rounds!r}")
        if isinstance(self.max_critic_repair_rounds, bool) or self.max_critic_repair_rounds < 0:
            raise ValueError(f"max_critic_repair_rounds must be >= 0, got {self.max_critic_repair_rounds!r}")
        object.__setattr__(self, "branch_deadline_s", _validate_opt_timeout(self.branch_deadline_s, "branch_deadline_s"))
        object.__setattr__(
            self, "post_unlock_grace_s", _validate_opt_timeout(self.post_unlock_grace_s, "post_unlock_grace_s", allow_zero=True)
        )
        if not isinstance(self.builder_family, str) or not self.builder_family.strip():
            raise ValueError("builder_family must be a non-empty string")
        if not isinstance(self.critic_family, str) or not self.critic_family.strip():
            raise ValueError("critic_family must be a non-empty string")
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
    receipt: Stage2aEvalReceipt
    rank_key: tuple[int, int, int, int, int, float]


@dataclass(frozen=True)
class V5RunResult:
    """Structured final output returned by V5Workflow.run()."""

    final_state: WorkflowState
    winning_branch: str | None
    stage2a_receipt: Stage2aEvalReceipt | None
    holdout_receipt: HostEvalReceipt | None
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


def _default_stage2a_evaluator(app_dir: Path, config: Stage2aEvalConfig, *, policy: PolicyThresholds | None = None) -> Any:
    from v3.host_runner import evaluate_stage2a_bundle

    return evaluate_stage2a_bundle(app_dir, config, policy=policy)


def _default_holdout_evaluator(
    app_dir: Path,
    vault_dir: Path,
    ledger_path: Path,
    config: HoldoutEvalConfig,
    *,
    policy: PolicyThresholds | None = None,
) -> Any:
    from v3.host_runner import evaluate_sealed_holdout_and_scenarios

    return evaluate_sealed_holdout_and_scenarios(app_dir, vault_dir, ledger_path, config, policy=policy)


def _get_field(obj: Any, name: str, default: Any = None) -> Any:
    if obj is None:
        return default
    return obj.get(name, default) if isinstance(obj, Mapping) else getattr(obj, name, default)


def _tight_rhat_rank(receipt: Any) -> int:
    ps = _get_field(receipt, "posterior_summary")
    if not isinstance(ps, Mapping):
        return 1
    if ps.get("rhat_nonfinite"):
        return 2
    mr = ps.get("max_rhat")
    if mr is None:
        return 1
    if isinstance(mr, bool) or not isinstance(mr, (int, float)):
        return 2
    fv = float(mr)
    return 0 if (math.isfinite(fv) and fv <= 1.05) else 2


def _compute_rank_key(receipt: Any) -> tuple[int, int, int, int, int, float]:
    unlock_rank = 0 if receipt.decision.stage2a_unlock_allowed else 1
    n_blocking = len(receipt.decision.blocking_violations)
    n_restrict = len(receipt.decision.restricting_violations)
    rolling_rep = _get_field(receipt, "rolling_report")
    oos_rank = 0 if (isinstance(rolling_rep, Mapping) and rolling_rep.get("independent_out_of_sample") is True) else 1
    rhat_rank = _tight_rhat_rank(receipt)
    wape = extract_wape(rolling_rep, conservative=True)
    if wape is None:
        wape = extract_wape(_get_field(receipt, "train_report"), conservative=True)
    return (unlock_rank, n_blocking, n_restrict, oos_rank, rhat_rank, wape if wape is not None else float("inf"))


def _short_err(exc: Exception) -> str:
    msg = " ".join(str(exc).split())[:200]
    return f"{type(exc).__name__}: {msg}" if msg else type(exc).__name__


def _is_cancelled(ev: threading.Event | None) -> bool:
    return ev is not None and ev.is_set()


def _receipt_to_dict(receipt: Any) -> dict[str, Any] | None:
    if receipt is None:
        return None
    if hasattr(receipt, "to_dict") and callable(receipt.to_dict):
        return receipt.to_dict()
    if dataclasses.is_dataclass(receipt):
        return dataclasses.asdict(receipt)
    return {"repr": repr(receipt)}


def _write_json(path: Path, payload: Mapping[str, Any]) -> Path:
    if path.is_symlink():
        path.unlink()
    write_json_atomic(path, payload)
    return path


def _write_host_decision(app_dir: Path, decision: StudyDecision, committed_digest: str, final_state: WorkflowState) -> Path:
    payload: dict[str, Any] = {
        "schema_version": 2, "committed_digest": committed_digest,
        "final_state": final_state.value, **decision_to_dict(decision),
    }
    return _write_json(Path(app_dir) / "output" / "host_decision.json", payload)


def _compose_build_prompt(work_dir: Path, branch_id: str) -> str:
    return f"{V5_STAGE2A_BUILD_PROMPT}\nWorkspace: `{work_dir}`\nCandidate branch: `{branch_id}`\n"


def _compose_repair_prompt(work_dir: Path, round_num: int, receipt: Any) -> str:
    viols = tuple(getattr(receipt, "violations", ()) or ()) + tuple(receipt.decision.blocking_violations)
    dedup = list({(v.code, v.subject, v.detail): v for v in viols}.values())
    payload = json.dumps([viol_to_dict(v) for v in dedup], indent=2, sort_keys=True)
    return f"{V5_STAGE2A_REPAIR_PROMPT}\nWorkspace: `{work_dir}` (repair round {round_num})\n```json\n{payload}\n```\n"


def _compose_critic_prompt(app_dir: Path, committed_digest: str, claim_ids: Sequence[str], s2a_path: Path) -> str:
    return (
        f"{V5_CROSS_FAMILY_CRITIC_PROMPT}\nWorkspace: `{app_dir}`\nCommitted artifact_digest: `{committed_digest}`\n"
        f"Declared claim_ids: {json.dumps(list(claim_ids))}\nPre-holdout host diagnostics: `{s2a_path}`\n"
    )


def _compose_critic_repair_prompt(work_dir: Path, round_num: int, findings: Sequence[ReviewFinding]) -> str:
    payload = json.dumps([f.to_dict() for f in findings], indent=2, sort_keys=True)
    return f"{V5_CRITIC_REPAIR_PROMPT}\nWorkspace: `{work_dir}` (critic repair round {round_num})\n```json\n{payload}\n```\n"


def _compose_critic_closure_prompt(
    work_dir: Path,
    digests: tuple[str, str],
    s2a_path: Path,
    open_findings: Sequence[ReviewFinding],
    claim_ids: Sequence[str],
) -> str:
    prev_d, new_d = digests
    payload = json.dumps([f.to_dict() for f in open_findings], indent=2, sort_keys=True)
    return (
        f"{V5_CRITIC_CLOSURE_PROMPT}\nWorkspace: `{work_dir}`\nPrevious artifact_digest: `{prev_d}`\n"
        f"New artifact_digest: `{new_d}`\nDeclared claim_ids: {json.dumps(list(claim_ids))}\n"
        f"Updated pre-holdout diagnostics: `{s2a_path}`\nOpen findings to re-audit:\n```json\n{payload}\n```\n"
    )


def _compose_publish_prompt(app_dir: Path, numbers_path: Path, decision_path: Path) -> str:
    return f"{V5_STAGE5_PUBLISH_PROMPT}\nWorkspace: `{app_dir}`\nHost numbers: `{numbers_path}`\nHost decision: `{decision_path}`\n"


def _with_stage2a_opts(cfg: Any, vault_dir: Path, state_dir: Path, self_abstain: bool) -> Any:
    if not dataclasses.is_dataclass(cfg):
        return cfg
    fnames = {f.name for f in dataclasses.fields(cfg)}
    updates: dict[str, Any] = {}
    if "forbidden_roots" in fnames:
        existing = tuple(getattr(cfg, "forbidden_roots", ()) or ())
        extra = (str(vault_dir.resolve()), str((state_dir / "holdout_ledger.json").resolve()))
        updates["forbidden_roots"] = tuple(dict.fromkeys((*existing, *extra)))
    if "self_abstain" in fnames and self_abstain:
        updates["self_abstain"] = True
    return dataclasses.replace(cfg, **updates) if updates else cfg


def _update_holdout_config(
    cfg: Any,
    ledger: ReviewLedger,
    has_cross_family: bool,
    *,
    s2a_receipt: Any,
    committed_digest: str,
) -> Any:
    if not dataclasses.is_dataclass(cfg):
        raise TypeError(f"holdout_config must be a dataclass, got {type(cfg).__name__}")
    fnames = {f.name for f in dataclasses.fields(cfg)}
    updates: dict[str, Any] = {"review_ledger": ledger, "has_cross_family_review": has_cross_family}
    if "stage2a_receipt" in fnames:
        updates["stage2a_receipt"] = s2a_receipt
    if "expected_digest" in fnames and committed_digest:
        updates["expected_digest"] = committed_digest
    return dataclasses.replace(cfg, **updates)


def _has_self_abstain(receipt: Any, build_meta: Mapping[str, Any] | None) -> bool:
    if isinstance(build_meta, Mapping) and bool(build_meta.get("self_abstain", False)):
        return True
    viols = tuple(getattr(receipt, "violations", ()) or ()) + tuple(receipt.decision.blocking_violations)
    return any(v.code == FailureCode.SELF_DECLARED_NOT_READY for v in viols)


def _rank_key_json(rank_key: tuple[int, int, int, int, int, float]) -> list[Any]:
    return [
        rank_key[0], rank_key[1], rank_key[2], rank_key[3], rank_key[4],
        rank_key[5] if math.isfinite(rank_key[5]) else None,
    ]


def _progress_signature(receipt: Any) -> tuple[Any, ...]:
    block_sig = tuple(sorted((v.code.value, v.subject, v.state.value) for v in receipt.decision.blocking_violations))
    rest_sig = tuple(sorted((v.code.value, v.subject, v.state.value) for v in receipt.decision.restricting_violations))
    rank = _compute_rank_key(receipt)
    wape_r = round(rank[-1], 6) if math.isfinite(rank[-1]) else "inf"
    return (block_sig, rest_sig, rank[3], rank[4], wape_r)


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
        builder_fn: BuilderFn,
        critic_fn: CriticFn | None = None,
        publisher_fn: PublisherFn | None = None,
        stage2a_evaluator: Stage2aEvaluatorFn | None = None,
        holdout_evaluator: HoldoutEvaluatorFn | None = None,
        **opts: Any,
    ) -> None:
        unknown = sorted(k for k in opts if k not in _INIT_OPT_KEYS)
        if unknown:
            raise TypeError(f"V5Workflow.__init__() got unexpected keyword argument(s): {unknown}")
        self._cfg = config
        self._builder_fn = builder_fn
        self._critic_fn = critic_fn
        self._critic_closure_fn: CriticClosureFn | None = opts.get("critic_closure_fn")
        self._publisher_fn = publisher_fn
        self._stage2a_eval = stage2a_evaluator or _default_stage2a_evaluator
        self._holdout_eval = holdout_evaluator or _default_holdout_evaluator
        self._policy: PolicyThresholds | None = opts.get("policy")
        self._transitions: list[str] = []

    def _record(self, state: WorkflowState) -> None:
        self._transitions.append(state.value)

    def _eval_stage2a(self, work_dir: Path, meta: Mapping[str, Any] | None) -> Any:
        abstained = isinstance(meta, Mapping) and bool(meta.get("self_abstain", False))
        s2a_cfg = _with_stage2a_opts(self._cfg.stage2a_config, self._cfg.vault_dir, self._cfg.state_dir, abstained)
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

    def _run_single_branch(
        self,
        branch_id: str,
        work_dir: Path,
        *,
        record_transitions: bool,
        cancel_event: threading.Event | None = None,
    ) -> BranchCandidateResult | None:
        if _is_cancelled(cancel_event):
            return None
        if record_transitions:
            self._record(WorkflowState.STAGE2A_BUILD)
        meta = self._call_builder(_compose_build_prompt(work_dir, branch_id), work_dir, branch_id, cancel_event)
        if _is_cancelled(cancel_event):
            return None
        if record_transitions:
            self._record(WorkflowState.HOST_STAGE2A_EVAL)
        receipt = self._eval_stage2a(work_dir, meta)

        for r_idx in range(1, self._cfg.max_repair_rounds + 1):
            if _is_cancelled(cancel_event):
                return None
            if receipt.decision.stage2a_unlock_allowed or _has_self_abstain(receipt, meta):
                break
            prev_sig = _progress_signature(receipt)
            if record_transitions:
                self._record(WorkflowState.STAGE2A_BUILD)
            meta = self._call_builder(
                _compose_repair_prompt(work_dir, r_idx, receipt), work_dir, f"{branch_id}:repair_{r_idx}", cancel_event
            )
            if _is_cancelled(cancel_event):
                return None
            if record_transitions:
                self._record(WorkflowState.HOST_STAGE2A_EVAL)
            receipt = self._eval_stage2a(work_dir, meta)
            if receipt.decision.stage2a_unlock_allowed or _has_self_abstain(receipt, meta):
                break
            if _progress_signature(receipt) == prev_sig:
                break
        if _is_cancelled(cancel_event):
            return None
        branch_rcpt_path = self._cfg.state_dir / "branches" / branch_id / "stage2a_receipt.json"
        _write_json(branch_rcpt_path, _receipt_to_dict(receipt) or {})
        return BranchCandidateResult(branch_id, work_dir, receipt, _compute_rank_key(receipt))

    def _collect_parallel_branches(
        self,
        branch_specs: Sequence[tuple[str, Path]],
    ) -> tuple[list[BranchCandidateResult], list[str], dict[str, str]]:
        if self._cfg.branch_deadline_s is not None and self._cfg.post_unlock_grace_s is None and len(branch_specs) > 1:
            print(
                "[v5] note: branch_deadline_s set without post_unlock_grace_s; "
                "all branches wait up to branch_deadline_s",
                flush=True,
            )
        cancel_event = threading.Event()
        pool = ThreadPoolExecutor(max_workers=len(branch_specs))
        fut_map = {
            pool.submit(self._run_single_branch, bid, bdir, record_transitions=False, cancel_event=cancel_event): bid
            for bid, bdir in branch_specs
        }
        pending = set(fut_map)
        candidates: list[BranchCandidateResult] = []
        errors: dict[str, str] = {}
        hard_dl = (time.monotonic() + self._cfg.branch_deadline_s) if self._cfg.branch_deadline_s is not None else None
        grace_dl: float | None = None
        try:
            while pending:
                dls = [d for d in (hard_dl, grace_dl) if d is not None]
                timeout = (min(dls) - time.monotonic()) if dls else None
                if timeout is not None and timeout <= 0.0:
                    break
                done, pending = wait(pending, timeout=timeout, return_when=FIRST_COMPLETED)
                if not done:
                    break
                for fut in done:
                    try:
                        cand = fut.result()
                    except Exception as exc:
                        errors[fut_map[fut]] = _short_err(exc)
                        continue
                    if cand is None:
                        continue
                    candidates.append(cand)
                    if cand.receipt.decision.stage2a_unlock_allowed and grace_dl is None:
                        if self._cfg.post_unlock_grace_s is not None:
                            grace_dl = time.monotonic() + self._cfg.post_unlock_grace_s
        finally:
            if pending:
                cancel_event.set()
                join_s = 3.0 if accepts_kwarg(self._builder_fn, "cancel_event") else 0.05
                wait(pending, timeout=join_s)
            pool.shutdown(wait=False, cancel_futures=True)
        return candidates, sorted(fut_map[f] for f in pending), errors

    def _promote_and_verify(self, src_dir: Path, expected_digest: str) -> None:
        promote_branch(src_dir, self._cfg.app_dir)
        if self._stage2a_eval is _default_stage2a_evaluator:
            promoted_digest = compute_bundle_digest(self._cfg.app_dir)
            if promoted_digest != expected_digest:
                raise SchemaError(f"Promoted bundle digest {promoted_digest} != expected digest {expected_digest}")

    def _run_stage2a_stage(self) -> tuple[BranchCandidateResult, list[dict[str, Any]]]:
        k_branches = self._cfg.parallel_branches
        if k_branches == 1:
            cand = self._run_single_branch("branch_0", self._cfg.app_dir, record_transitions=True)
            if cand is None:
                raise RuntimeError("Single Stage-2a branch cancelled unexpectedly")
            return cand, [self._branch_summary_row(cand)]

        self._record(WorkflowState.STAGE2A_BUILD)
        branch_specs = [(f"branch_{i}", self._cfg.state_dir / "branches" / f"branch_{i}") for i in range(k_branches)]
        for _, bdir in branch_specs:
            clone_for_branch(self._cfg.app_dir, bdir, self._cfg.state_dir)

        candidates, timed_out, errors = self._collect_parallel_branches(branch_specs)
        self._record(WorkflowState.HOST_STAGE2A_EVAL)
        summary = [self._branch_summary_row(c) for c in sorted(candidates, key=lambda c: (c.rank_key, c.branch_id))]
        summary.extend({"branch_id": bid, "rank_key": None, "unlock_allowed": False, "status": "timed_out"} for bid in timed_out)
        summary.extend(
            {"branch_id": bid, "rank_key": None, "unlock_allowed": False, "status": f"error: {msg}"}
            for bid, msg in sorted(errors.items())
        )
        if not candidates:
            if errors and not timed_out:
                raise RuntimeError(f"All Stage-2a branches failed: {errors}")
            return _timeout_blocked_candidate(self._cfg, self._policy), summary
        candidates.sort(key=lambda c: (c.rank_key, c.branch_id))
        winner = candidates[0]
        if winner.receipt.decision.stage2a_unlock_allowed:
            self._promote_and_verify(winner.work_dir, winner.receipt.committed_digest)
        return winner, summary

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
            _write_json(self._cfg.state_dir / "stage2a_receipt.json", _receipt_to_dict(receipt_b) or {})
            _write_json(self._cfg.state_dir / "review_ledger.json", merged.to_dict())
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

    def _run_one_critic_repair(
        self,
        r_idx: int,
        cur_digest: str,
        cur_ledger: ReviewLedger,
        repairable: Sequence[ReviewFinding],
    ) -> tuple[Any | None, str | None, ReviewLedger | None, dict[str, Any]]:
        repair_dir = self._cfg.state_dir / f"critic_repair_{r_idx}"
        clone_for_branch(self._cfg.app_dir, repair_dir, self._cfg.state_dir)
        try:
            meta = self._builder_fn(_compose_critic_repair_prompt(repair_dir, r_idx, repairable), repair_dir, f"critic_repair_{r_idx}")
            receipt_b = self._eval_stage2a(repair_dir, meta)
        except Exception as exc:
            return None, None, None, {"round": r_idx, "promoted": False, "reason": f"builder_or_eval_error: {_short_err(exc)}"}
        digest_b = str(getattr(receipt_b, "committed_digest", ""))
        if not receipt_b.decision.stage2a_unlock_allowed or not digest_b or digest_b == cur_digest:
            why = "unlock_denied" if not receipt_b.decision.stage2a_unlock_allowed else "digest_unchanged"
            return None, None, None, {"round": r_idx, "promoted": False, "reason": why}
        s2a_b_path = _write_json(self._cfg.state_dir / f"stage2a_receipt_repair_{r_idx}.json", _receipt_to_dict(receipt_b) or {})
        claim_ids = tuple(_get_field(self._cfg.holdout_config, "claim_ids", ()) or ())
        cl_prompt = _compose_critic_closure_prompt(
            repair_dir, (cur_digest, digest_b), s2a_b_path, cur_ledger.open_findings(cur_digest), claim_ids
        )
        closure_fn = self._critic_closure_fn
        if closure_fn is None:
            return None, None, None, {"round": r_idx, "promoted": False, "reason": "missing_critic_closure_fn"}
        try:
            raw_cl = closure_fn(cl_prompt, repair_dir, digest_b)
            merged = merge_critic_closure(
                raw_cl, ledger_a=cur_ledger, committed_digest=digest_b, critic_family=self._cfg.critic_family
            )
        except Exception as exc:
            return None, None, None, {"round": r_idx, "promoted": False, "reason": f"closure_error: {_short_err(exc)}"}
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
        for r_idx in range(1, self._cfg.max_critic_repair_rounds + 1):
            repairable = repairable_pivotal_findings(cur_l, cur_d)
            if not repairable:
                break
            info["attempted"] = True
            next_r, next_d, next_l, r_rec = self._run_one_critic_repair(r_idx, cur_d, cur_l, repairable)
            info["rounds"].append(r_rec)
            if next_r is None or next_d is None or next_l is None:
                break
            cur_r, cur_d, cur_l = next_r, next_d, next_l
            info["promoted"] = True
        return cur_r, cur_d, cur_l, info

    def _write_workflow_receipt(
        self,
        result: V5RunResult,
        branch_summary: list[dict[str, Any]],
        restored: list[str],
        extras: Mapping[str, Any] | None = None,
    ) -> None:
        ex = dict(extras or {})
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
        _write_host_decision(self._cfg.app_dir, dec, committed_digest, WorkflowState.BLOCKED)
        blocked = V5RunResult(
            final_state=WorkflowState.BLOCKED, winning_branch=winner.branch_id,
            stage2a_receipt=winner.receipt, holdout_receipt=holdout_receipt, decision=dec,
            review_ledger=ledger or ReviewLedger(), host_numbers_path=None, transitions=tuple(self._transitions),
        )
        self._write_workflow_receipt(blocked, branch_summary, [], extras)
        return blocked

    def _publish_outputs(self, holdout_receipt: Any) -> tuple[Path, list[str], str | None, dict[str, Any] | None]:
        out_dir = self._cfg.app_dir / "output"
        committed_digest = str(holdout_receipt.committed_digest)
        decision_path = _write_host_decision(
            self._cfg.app_dir, holdout_receipt.decision, committed_digest, WorkflowState.HOST_HOLDOUT_EVAL
        )
        numbers_path = render_host_numbers(self._cfg.app_dir, holdout_receipt)
        protected = [decision_path, numbers_path, out_dir / "host_holdout_receipt.json", out_dir / "scenarios.csv"]
        snapshots = snapshot_files(protected)
        restored: list[str] = []
        pub_err: str | None = None
        try:
            if self._publisher_fn is not None:
                self._publisher_fn(_compose_publish_prompt(self._cfg.app_dir, numbers_path, decision_path), self._cfg.app_dir)
        except Exception as exc:
            pub_err = str(exc)
        finally:
            restored = restore_if_tampered(snapshots)
        brief_render, render_err = render_brief_checked(out_dir, numbers_path)
        combined_err = pub_err or render_err
        final_st = WorkflowState.BLOCKED if (restored or combined_err) else WorkflowState.PUBLISHED
        _write_host_decision(self._cfg.app_dir, holdout_receipt.decision, committed_digest, final_st)
        return numbers_path, restored, combined_err, brief_render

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
        s2a_path = _write_json(self._cfg.state_dir / "stage2a_receipt.json", _receipt_to_dict(s2a_receipt) or {})
        ledger, has_cross_family, critic_err = self._run_critic_stage(committed_digest, s2a_path)
        s2a_receipt, committed_digest, ledger, repair_info = self._maybe_run_critic_repair(
            s2a_receipt, committed_digest, ledger, has_cross_family
        )
        winner = dataclasses.replace(winner, receipt=s2a_receipt)

        self._record(WorkflowState.HOST_HOLDOUT_EVAL)
        updated_cfg = _update_holdout_config(
            self._cfg.holdout_config, ledger, has_cross_family, s2a_receipt=s2a_receipt, committed_digest=committed_digest
        )
        holdout_receipt = self._holdout_eval(
            self._cfg.app_dir, self._cfg.vault_dir, self._cfg.state_dir / "holdout_ledger.json",
            updated_cfg, policy=self._policy,
        )
        if holdout_receipt.decision.verdict == StudyVerdict.INVALID:
            return self._finalize_blocked(
                winner, branch_summary, committed_digest,
                holdout_receipt=holdout_receipt, ledger=ledger,
                extras={"critic_error": critic_err, "critic_repair": repair_info},
            )

        numbers_path, restored, pub_err, brief_render = self._publish_outputs(holdout_receipt)
        final_st = WorkflowState.BLOCKED if (restored or pub_err) else WorkflowState.PUBLISHED
        self._record(final_st)
        result = V5RunResult(
            final_state=final_st, winning_branch=winner.branch_id, stage2a_receipt=s2a_receipt,
            holdout_receipt=holdout_receipt, decision=holdout_receipt.decision, review_ledger=ledger,
            host_numbers_path=str(numbers_path), transitions=tuple(self._transitions),
        )
        self._write_workflow_receipt(
            result, branch_summary, restored,
            {"critic_error": critic_err or pub_err, "critic_repair": repair_info, "brief_render": brief_render},
        )
        return result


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
