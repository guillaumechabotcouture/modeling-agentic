"""Layer-5 clean Option II+ v5 workflow state machine and parallel tournament.

Coordinates Stage-2a build/repair (single or bounded parallel branches), digest-bound
cross-family critic review, host-only sealed holdout evaluation carrying Stage-2a evidence,
and immutable host-rendered publication numbers. Zero domain literals.
"""
from __future__ import annotations

import csv
import dataclasses
import hashlib
import json
import math
import shutil
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Mapping, Sequence

from v3.decide import StudyDecision
from v3.error_codes import FailureCode, PolicyThresholds, StudyVerdict, Violation
from v3.host_cleanroom import compute_bundle_digest, decision_to_dict, viol_to_dict, write_json_atomic
from v3.prompts.v5_templates import (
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
PublisherFn = Callable[[str, Path], Mapping[str, Any]]
Stage2aEvaluatorFn = Callable[..., Any]
HoldoutEvaluatorFn = Callable[..., Any]

_WAPE_KEYS = ("pooled_wape", "equal_group_wape", "wape", "overall_wape", "mean_wape")
_POINT_COLS = ("point", "median", "mean", "value", "p50")
_LO_COLS = ("ci_low", "lo", "p05", "ci_lo", "q05", "low")
_HI_COLS = ("ci_high", "hi", "p95", "ci_hi", "q95", "high")
_INDEX_COLS = frozenset({"scenario", "period", "seed", "draw_id", "stratum"})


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
    """Immutable configuration for V5Workflow execution."""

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

    def __post_init__(self) -> None:
        object.__setattr__(self, "app_dir", Path(self.app_dir))
        object.__setattr__(self, "state_dir", Path(self.state_dir))
        object.__setattr__(self, "vault_dir", Path(self.vault_dir))
        if isinstance(self.parallel_branches, bool) or not (1 <= self.parallel_branches <= 3):
            raise ValueError(f"parallel_branches must be in 1..3, got {self.parallel_branches!r}")
        if isinstance(self.max_repair_rounds, bool) or self.max_repair_rounds < 0:
            raise ValueError(f"max_repair_rounds must be >= 0, got {self.max_repair_rounds!r}")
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
    rank_key: tuple[int, int, int, float]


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


def _to_finite(val: Any) -> float | None:
    if isinstance(val, bool) or val is None:
        return None
    try:
        num = float(val)
    except (TypeError, ValueError):
        return None
    return num if math.isfinite(num) else None


def _get_field(obj: Any, name: str, default: Any = None) -> Any:
    if obj is None:
        return default
    return obj.get(name, default) if isinstance(obj, Mapping) else getattr(obj, name, default)


def _extract_wape(report: Any, *, conservative: bool = False) -> float | None:
    if report is None:
        return None
    if conservative:
        vals = [v for k in ("pooled_wape", "equal_group_wape") if (v := _to_finite(_get_field(report, k))) is not None]
        if vals:
            return max(vals)
    for key in _WAPE_KEYS:
        val = _to_finite(_get_field(report, key))
        if val is not None:
            return val
    return None


def _compute_rank_key(receipt: Any) -> tuple[int, int, int, float]:
    unlock_rank = 0 if receipt.decision.stage2a_unlock_allowed else 1
    n_blocking = len(receipt.decision.blocking_violations)
    n_restrict = len(receipt.decision.restricting_violations)
    wape = _extract_wape(_get_field(receipt, "rolling_report"), conservative=True)
    if wape is None:
        wape = _extract_wape(_get_field(receipt, "train_report"), conservative=True)
    return (unlock_rank, n_blocking, n_restrict, wape if wape is not None else float("inf"))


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


def _first_float(row: Mapping[str, Any], keys: Sequence[str]) -> float | None:
    for key in keys:
        if (val := _to_finite(row.get(key))) is not None:
            return val
    return None


def _emit_group_token(tokens: dict[str, Any], scen: str, tgt: str, rows: Sequence[Mapping[str, Any]]) -> None:
    if len(rows) == 1:
        row = rows[0]
        for suf, cols in (("point", _POINT_COLS), ("lo", _LO_COLS), ("hi", _HI_COLS)):
            if (val := _first_float(row, cols)) is not None:
                tokens[f"R:scen:{scen}:{tgt}:{suf}"] = val
        return
    for row in rows:
        per = str(row.get("period", "")).strip()
        if per and (pt := _first_float(row, _POINT_COLS)) is not None:
            tokens[f"R:scen:{scen}:{tgt}:{per}:point"] = pt


def _populate_long_scenarios(rows: Sequence[Mapping[str, Any]], tgt_col: str, tokens: dict[str, Any]) -> None:
    grouped: dict[tuple[str, str], list[Mapping[str, Any]]] = {}
    for row in rows:
        scen, tgt = str(row.get("scenario", "")).strip(), str(row.get(tgt_col, "")).strip()
        if scen and tgt:
            grouped.setdefault((scen, tgt), []).append(row)
    for (scen, tgt), grp in sorted(grouped.items()):
        _emit_group_token(tokens, scen, tgt, grp)


def _populate_wide_scenarios(rows: Sequence[Mapping[str, Any]], fieldnames: Sequence[str], tokens: dict[str, Any]) -> None:
    target_cols = [c for c in fieldnames if c and c not in _INDEX_COLS]
    by_scen: dict[str, list[Mapping[str, Any]]] = {}
    for row in rows:
        if scen := str(row.get("scenario", "")).strip():
            by_scen.setdefault(scen, []).append(row)
    for scen, grp in sorted(by_scen.items()):
        if len(grp) == 1:
            tokens.update({f"R:scen:{scen}:{c}:point": v for c in target_cols if (v := _to_finite(grp[0].get(c))) is not None})


def _populate_scenario_tokens(receipt: Any, tokens: dict[str, Any], app_dir: Path) -> None:
    in_mem = _get_field(receipt, "scenarios_rows")
    if in_mem:
        rows = list(in_mem)
        fnames = list(rows[0].keys()) if rows else []
        tgt_col = "target_id" if "target_id" in fnames else ("target" if "target" in fnames else "")
        if tgt_col:
            _populate_long_scenarios(rows, tgt_col, tokens)
            return
    csv_path_raw = _get_field(receipt, "scenarios_csv_path")
    if not csv_path_raw:
        return
    csv_path = Path(csv_path_raw) if Path(csv_path_raw).is_absolute() else (Path(app_dir) / str(csv_path_raw))
    if not csv_path.is_file() or csv_path.is_symlink():
        return
    expected_sha = str(_get_field(receipt, "scenarios_sha256", "") or "")
    if expected_sha:
        actual_sha = f"sha256:{hashlib.sha256(csv_path.read_bytes()).hexdigest()}"
        if actual_sha != expected_sha:
            raise SchemaError(f"scenarios.csv digest mismatch: {actual_sha} != {expected_sha}")
    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        fnames, rows = list(reader.fieldnames or ()), list(reader)
    if not rows or "scenario" not in fnames:
        return
    tgt_col = "target" if "target" in fnames else ("target_id" if "target_id" in fnames else "")
    if tgt_col:
        _populate_long_scenarios(rows, tgt_col, tokens)
    else:
        _populate_wide_scenarios(rows, fnames, tokens)


def _populate_holdout_tokens(report: Any, tokens: dict[str, Any]) -> None:
    if (wape := _extract_wape(report)) is not None:
        tokens["R:holdout_wape"] = wape
    for attr, tok in (
        ("coverage_95", "R:holdout_coverage"), ("coverage_90", "R:holdout_coverage"),
        ("coverage", "R:holdout_coverage"), ("mean_crps", "R:holdout_crps"), ("crps", "R:holdout_crps"),
    ):
        if tok not in tokens and (val := _to_finite(_get_field(report, attr))) is not None:
            tokens[tok] = val
    per_target = _get_field(report, "per_target")
    if isinstance(per_target, Mapping):
        tokens.update({f"R:holdout:{tid}:wape": tw for tid, sub in sorted(per_target.items()) if (tw := _extract_wape(sub)) is not None})


def _set_scalar_token(tokens: dict[str, Any], key: str, val: Any) -> None:
    num = _to_finite(val)
    if num is not None:
        tokens[key] = num
    elif isinstance(val, str):
        tokens[key] = val


def _populate_cea_tokens(cea: Any, tokens: dict[str, Any]) -> None:
    if not isinstance(cea, Mapping):
        return
    for key, val in sorted(cea.items()):
        if isinstance(val, Mapping):
            for sub_k, sub_v in sorted(val.items()):
                _set_scalar_token(tokens, f"R:cea:{key}:{sub_k}", sub_v)
        elif key == "frontier" and isinstance(val, Sequence) and not isinstance(val, (str, bytes)):
            for row in val:
                strat = row.get("strategy") if isinstance(row, Mapping) else None
                if isinstance(strat, str) and strat:
                    for fk in ("cost", "effect", "inc_cost", "inc_effect", "icer", "comparator", "status"):
                        if fk in row:
                            _set_scalar_token(tokens, f"R:cea:frontier:{strat}:{fk}", row[fk])
        else:
            _set_scalar_token(tokens, f"R:cea:{key}", val)


def render_host_numbers(app_dir: Path, holdout_receipt: Any) -> Path:
    """Render authoritative immutable output/host_numbers.json reference tokens."""
    decision: StudyDecision = holdout_receipt.decision
    tokens: dict[str, Any] = {
        "R:meta:committed_digest": str(holdout_receipt.committed_digest),
        "R:meta:holdout_looks": int(holdout_receipt.holdout_looks),
        "R:decision:verdict": decision.verdict.value,
        "R:decision:stage2a_unlock_allowed": bool(decision.stage2a_unlock_allowed),
    }
    for cid, tier in sorted(decision.claim_tiers.items()):
        tokens[f"R:claim:{cid}:tier"] = tier.value
    _populate_holdout_tokens(_get_field(holdout_receipt, "holdout_report"), tokens)
    _populate_scenario_tokens(holdout_receipt, tokens, Path(app_dir))
    _populate_cea_tokens(_get_field(holdout_receipt, "cea_summary"), tokens)
    return _write_json(Path(app_dir) / "output" / "host_numbers.json", tokens)


def _write_host_decision(app_dir: Path, decision: StudyDecision, committed_digest: str, final_state: WorkflowState) -> Path:
    payload: dict[str, Any] = {
        "schema_version": 2, "committed_digest": committed_digest,
        "final_state": final_state.value, **decision_to_dict(decision),
    }
    return _write_json(Path(app_dir) / "output" / "host_decision.json", payload)


def _overlaps(a: Path, b: Path) -> bool:
    ar, br = a.resolve(), b.resolve()
    return ar == br or ar in br.parents or br in ar.parents


def _verify_dir_isolation(app_dir: Path, state_dir: Path, vault_dir: Path) -> None:
    pairs = (
        ("vault_dir", vault_dir, "app_dir", app_dir),
        ("vault_dir", vault_dir, "state_dir", state_dir),
        ("state_dir", state_dir, "app_dir", app_dir),
    )
    for na, pa, nb, pb in pairs:
        if _overlaps(pa, pb):
            raise ValueError(f"{na} ({pa.resolve()}) must be strictly isolated from {nb} ({pb.resolve()})")


def _clone_for_branch(app_dir: Path, branch_dir: Path, state_dir: Path) -> None:
    if branch_dir.exists():
        shutil.rmtree(branch_dir)
    branch_dir.parent.mkdir(parents=True, exist_ok=True)
    state_res = state_dir.resolve()

    def _ignore(src: str, names: list[str]) -> set[str]:
        src_p = Path(src).resolve()
        return {n for n in names if n in ("__pycache__", ".git") or (src_p / n).resolve() == state_res}

    shutil.copytree(app_dir, branch_dir, symlinks=False, ignore=_ignore)


def _promote_branch(branch_dir: Path, app_dir: Path) -> None:
    """Stage-validate and promote model/ and output/ from winning branch with rollback safety."""
    branch_res = branch_dir.resolve()
    for sub in ("model", "output"):
        src = branch_dir / sub
        if not src.exists():
            continue
        for item in [src, *src.rglob("*")]:
            if item.is_symlink() and not item.resolve().is_relative_to(branch_res):
                raise SchemaError(f"Branch artifact symlink escapes {branch_res}: {item}")
    for sub in ("model", "output"):
        src, dst = branch_dir / sub, app_dir / sub
        if not src.exists():
            continue
        stage, backup = app_dir / f".promote_{sub}_new", app_dir / f".promote_{sub}_bak"
        for tmp in (stage, backup):
            if tmp.exists():
                shutil.rmtree(tmp)
        shutil.copytree(src, stage, symlinks=False)
        if dst.exists():
            dst.rename(backup)
        try:
            stage.rename(dst)
        except Exception:
            if backup.exists() and not dst.exists():
                backup.rename(dst)
            raise
        finally:
            if backup.exists():
                shutil.rmtree(backup, ignore_errors=True)
            if stage.exists():
                shutil.rmtree(stage, ignore_errors=True)


def _snapshot_files(paths: Sequence[Path]) -> list[tuple[Path, bytes, str]]:
    snaps: list[tuple[Path, bytes, str]] = []
    for p in paths:
        if p.is_file() and not p.is_symlink():
            raw = p.read_bytes()
            snaps.append((p, raw, hashlib.sha256(raw).hexdigest()))
    return snaps


def _restore_if_tampered(snapshots: Sequence[tuple[Path, bytes, str]]) -> list[str]:
    restored: list[str] = []
    for path, orig_bytes, orig_sha in snapshots:
        tampered = path.is_symlink() or not path.is_file()
        if not tampered:
            tampered = hashlib.sha256(path.read_bytes()).hexdigest() != orig_sha
        if tampered:
            if path.is_symlink() or path.exists():
                path.unlink()
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(orig_bytes)
            restored.append(path.name)
    return restored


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


def _compose_publish_prompt(app_dir: Path, numbers_path: Path, decision_path: Path) -> str:
    return f"{V5_STAGE5_PUBLISH_PROMPT}\nWorkspace: `{app_dir}`\nHost numbers: `{numbers_path}`\nHost decision: `{decision_path}`\n"


def _parse_critic_findings(
    raw_findings: Sequence[Any] | None,
    *,
    committed_digest: str,
    critic_family: str,
) -> ReviewLedger:
    if raw_findings is None:
        raise SchemaError("critic_fn returned None instead of a list of findings")
    if isinstance(raw_findings, (str, bytes, Mapping)) or not isinstance(raw_findings, Sequence):
        raise SchemaError(f"critic_fn must return a sequence of finding mappings, got {type(raw_findings).__name__}")
    parsed: list[ReviewFinding] = []
    for idx, item in enumerate(raw_findings):
        if isinstance(item, ReviewFinding):
            payload = item.to_dict()
        elif isinstance(item, Mapping):
            payload = dict(item)
        else:
            raise SchemaError(f"critic_findings[{idx}]: expected mapping, got {type(item).__name__}")
        if "artifact_digest" in payload and payload["artifact_digest"] != committed_digest:
            raise SchemaError(
                f"critic_findings[{idx}]: artifact_digest {payload['artifact_digest']!r} != {committed_digest!r}"
            )
        payload.setdefault("reviewer", f"{critic_family}_critic")
        payload["reviewer_family"] = critic_family
        payload["artifact_digest"] = committed_digest
        parsed.append(ReviewFinding.from_dict(payload, ctx=f"critic_findings[{idx}]"))
    return ReviewLedger(findings=tuple(parsed))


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


def _rank_key_json(rank_key: tuple[int, int, int, float]) -> list[Any]:
    return [rank_key[0], rank_key[1], rank_key[2], rank_key[3] if math.isfinite(rank_key[3]) else None]


def _progress_signature(receipt: Any) -> tuple[Any, ...]:
    block_sig = tuple(sorted((v.code.value, v.subject, v.state.value) for v in receipt.decision.blocking_violations))
    rest_sig = tuple(sorted((v.code.value, v.subject, v.state.value) for v in receipt.decision.restricting_violations))
    rank = _compute_rank_key(receipt)
    wape_r = round(rank[3], 6) if math.isfinite(rank[3]) else "inf"
    return (block_sig, rest_sig, wape_r)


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
        policy: PolicyThresholds | None = None,
    ) -> None:
        self._cfg = config
        self._builder_fn = builder_fn
        self._critic_fn = critic_fn
        self._publisher_fn = publisher_fn
        self._stage2a_eval = stage2a_evaluator or _default_stage2a_evaluator
        self._holdout_eval = holdout_evaluator or _default_holdout_evaluator
        self._policy = policy
        self._transitions: list[str] = []

    def _record(self, state: WorkflowState) -> None:
        self._transitions.append(state.value)

    def _eval_stage2a(self, work_dir: Path, meta: Mapping[str, Any] | None) -> Any:
        abstained = isinstance(meta, Mapping) and bool(meta.get("self_abstain", False))
        s2a_cfg = _with_stage2a_opts(self._cfg.stage2a_config, self._cfg.vault_dir, self._cfg.state_dir, abstained)
        return self._stage2a_eval(work_dir, s2a_cfg, policy=self._policy)

    def _run_single_branch(self, branch_id: str, work_dir: Path, *, record_transitions: bool) -> BranchCandidateResult:
        if record_transitions:
            self._record(WorkflowState.STAGE2A_BUILD)
        meta = self._builder_fn(_compose_build_prompt(work_dir, branch_id), work_dir, branch_id)
        if record_transitions:
            self._record(WorkflowState.HOST_STAGE2A_EVAL)
        receipt = self._eval_stage2a(work_dir, meta)

        for r_idx in range(1, self._cfg.max_repair_rounds + 1):
            if receipt.decision.stage2a_unlock_allowed or _has_self_abstain(receipt, meta):
                break
            prev_sig = _progress_signature(receipt)
            if record_transitions:
                self._record(WorkflowState.STAGE2A_BUILD)
            meta = self._builder_fn(_compose_repair_prompt(work_dir, r_idx, receipt), work_dir, f"{branch_id}:repair_{r_idx}")
            if record_transitions:
                self._record(WorkflowState.HOST_STAGE2A_EVAL)
            receipt = self._eval_stage2a(work_dir, meta)
            if receipt.decision.stage2a_unlock_allowed or _has_self_abstain(receipt, meta):
                break
            if _progress_signature(receipt) == prev_sig:
                break
        return BranchCandidateResult(branch_id, work_dir, receipt, _compute_rank_key(receipt))

    def _run_stage2a_stage(self) -> tuple[BranchCandidateResult, list[dict[str, Any]]]:
        k_branches = self._cfg.parallel_branches
        if k_branches == 1:
            cand = self._run_single_branch("branch_0", self._cfg.app_dir, record_transitions=True)
            return cand, [self._branch_summary_row(cand)]

        self._record(WorkflowState.STAGE2A_BUILD)
        branch_specs = [(f"branch_{i}", self._cfg.state_dir / "branches" / f"branch_{i}") for i in range(k_branches)]
        for _, bdir in branch_specs:
            _clone_for_branch(self._cfg.app_dir, bdir, self._cfg.state_dir)

        with ThreadPoolExecutor(max_workers=k_branches) as pool:
            futs = [pool.submit(self._run_single_branch, bid, bdir, record_transitions=False) for bid, bdir in branch_specs]
            candidates = [f.result() for f in futs]

        self._record(WorkflowState.HOST_STAGE2A_EVAL)
        candidates.sort(key=lambda c: (c.rank_key, c.branch_id))
        winner = candidates[0]
        if winner.receipt.decision.stage2a_unlock_allowed:
            _promote_branch(winner.work_dir, self._cfg.app_dir)
            if self._stage2a_eval is _default_stage2a_evaluator:
                promoted_digest = compute_bundle_digest(self._cfg.app_dir)
                if promoted_digest != winner.receipt.committed_digest:
                    raise SchemaError(
                        f"Promoted bundle digest {promoted_digest} != winner digest {winner.receipt.committed_digest}"
                    )
        return winner, [self._branch_summary_row(c) for c in candidates]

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
            ledger = _parse_critic_findings(raw, committed_digest=committed_digest, critic_family=self._cfg.critic_family)
        except SchemaError as exc:
            if "artifact_digest" in str(exc):
                raise
            return self._critic_fail(str(exc))
        except Exception as exc:
            return self._critic_fail(str(exc))
        _write_json(self._cfg.state_dir / "review_ledger.json", ledger.to_dict())
        return ledger, self._cfg.is_cross_family, None

    def _write_workflow_receipt(
        self,
        result: V5RunResult,
        branch_summary: list[dict[str, Any]],
        restored: list[str],
        critic_error: str | None = None,
    ) -> None:
        payload = {
            **result.to_dict(), "is_deep": self._cfg.is_deep,
            "builder_family": self._cfg.builder_family, "critic_family": self._cfg.critic_family,
            "branch_candidates": branch_summary, "host_artifacts_restored": restored,
            "critic_error": critic_error,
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
        restored: list[str] | None = None,
    ) -> V5RunResult:
        self._record(WorkflowState.BLOCKED)
        dec = holdout_receipt.decision if holdout_receipt is not None else winner.receipt.decision
        _write_host_decision(self._cfg.app_dir, dec, committed_digest, WorkflowState.BLOCKED)
        blocked = V5RunResult(
            final_state=WorkflowState.BLOCKED, winning_branch=winner.branch_id,
            stage2a_receipt=winner.receipt, holdout_receipt=holdout_receipt, decision=dec,
            review_ledger=ledger or ReviewLedger(), host_numbers_path=None, transitions=tuple(self._transitions),
        )
        self._write_workflow_receipt(blocked, branch_summary, list(restored or ()))
        return blocked

    def _publish_outputs(self, holdout_receipt: Any) -> tuple[Path, list[str], str | None]:
        out_dir = self._cfg.app_dir / "output"
        committed_digest = str(holdout_receipt.committed_digest)
        decision_path = _write_host_decision(
            self._cfg.app_dir, holdout_receipt.decision, committed_digest, WorkflowState.HOST_HOLDOUT_EVAL
        )
        numbers_path = render_host_numbers(self._cfg.app_dir, holdout_receipt)
        protected = [decision_path, numbers_path, out_dir / "host_holdout_receipt.json", out_dir / "scenarios.csv"]
        snapshots = _snapshot_files(protected)
        restored: list[str] = []
        pub_err: str | None = None
        try:
            if self._publisher_fn is not None:
                self._publisher_fn(_compose_publish_prompt(self._cfg.app_dir, numbers_path, decision_path), self._cfg.app_dir)
        except Exception as exc:
            pub_err = str(exc)
        finally:
            restored = _restore_if_tampered(snapshots)
        final_st = WorkflowState.BLOCKED if (restored or pub_err) else WorkflowState.PUBLISHED
        _write_host_decision(self._cfg.app_dir, holdout_receipt.decision, committed_digest, final_st)
        return numbers_path, restored, pub_err

    def run(self) -> V5RunResult:
        """Execute the clean v5 state machine end-to-end."""
        self._transitions = []
        self._record(WorkflowState.INIT)
        _verify_dir_isolation(self._cfg.app_dir, self._cfg.state_dir, self._cfg.vault_dir)
        self._cfg.app_dir.mkdir(parents=True, exist_ok=True)
        self._cfg.state_dir.mkdir(parents=True, exist_ok=True)
        self._record(WorkflowState.SEALED)

        winner, branch_summary = self._run_stage2a_stage()
        s2a_receipt = winner.receipt
        committed_digest = str(getattr(s2a_receipt, "committed_digest", ""))
        if not s2a_receipt.decision.stage2a_unlock_allowed:
            return self._finalize_blocked(winner, branch_summary, committed_digest)

        self._record(WorkflowState.COMMITTED)
        s2a_path = _write_json(self._cfg.state_dir / "stage2a_receipt.json", _receipt_to_dict(s2a_receipt) or {})
        ledger, has_cross_family, critic_err = self._run_critic_stage(committed_digest, s2a_path)

        self._record(WorkflowState.HOST_HOLDOUT_EVAL)
        updated_cfg = _update_holdout_config(
            self._cfg.holdout_config, ledger, has_cross_family, s2a_receipt=s2a_receipt, committed_digest=committed_digest
        )
        holdout_receipt = self._holdout_eval(
            self._cfg.app_dir, self._cfg.vault_dir, self._cfg.state_dir / "holdout_ledger.json",
            updated_cfg, policy=self._policy,
        )
        if holdout_receipt.decision.verdict == StudyVerdict.INVALID:
            return self._finalize_blocked(winner, branch_summary, committed_digest, holdout_receipt=holdout_receipt, ledger=ledger)

        numbers_path, restored, pub_err = self._publish_outputs(holdout_receipt)
        final_st = WorkflowState.BLOCKED if (restored or pub_err) else WorkflowState.PUBLISHED
        self._record(final_st)
        result = V5RunResult(
            final_state=final_st, winning_branch=winner.branch_id, stage2a_receipt=s2a_receipt,
            holdout_receipt=holdout_receipt, decision=holdout_receipt.decision, review_ledger=ledger,
            host_numbers_path=str(numbers_path), transitions=tuple(self._transitions),
        )
        self._write_workflow_receipt(result, branch_summary, restored, critic_error=critic_err or pub_err)
        return result


__all__ = [
    "BranchCandidateResult",
    "V5RunResult",
    "V5Workflow",
    "V5WorkflowConfig",
    "WorkflowState",
    "render_host_numbers",
]
