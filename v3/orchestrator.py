"""Core 5-stage (+ Stage 1.5/2a Consortium Box's Loop + Stage 2a.5 pre-policy gate) orchestrator for modeling-agentic v3."""
from __future__ import annotations

import concurrent.futures, contextlib, fcntl, hashlib, json, math, os, re, secrets, shutil, tempfile, threading, time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterator

from v3 import __version__, brief_format, claim_review, handoff, publish, verifier
from v3.adapters import run_claude, run_codex
from v3.adapters._proc import accepts_kwarg, reap_tagged_processes_detailed
from v3.adapters.codex_cli import DEFAULT_CODEX_FALLBACK_MODEL, DEFAULT_CODEX_MODEL
from v3.consortium import (
    _prototype_has_usable_artifacts, _score_single_prototype, prepare_consortium_workspace,
    run_consortium_and_autopsy, score_consortium_prototypes,
)
from v3.holdout_seal import HoldoutSealManager, hash_tree_recursive
from v3.lib.acquire_cache import DEFAULT_CACHE_DIR, validate_cache_dir
from v3.lib.compute import compute_status
from v3.prompts import (
    CAL_VISUAL_CRITIC_PROMPT, CLOUD_BURST_ADDENDUM, CRITIC_SIGNOFF_PROMPT,
    DEEP_STAGE1_ADDENDUM, DEEP_STAGE2A5_ADDENDUM, DEEP_STAGE2A_ADDENDUM, DEEP_STAGE2B_ADDENDUM, DEEP_STAGE5_ADDENDUM,
    SPEC_MATH_PROMPT, SPEC_POLICY_PROSE_PROMPT, SPEC_VISUAL_CAL_PROMPT,
    STAGE125_DATA_CRITIC_PROMPT, STAGE125_TOPUP_PROMPT, STAGE15_PHYSICS_CRITIQUE_PROMPT, STAGE15_PHYSICS_MEMO_PROMPT,
    STAGE1_PROMPT, STAGE2A5_PIVOTAL_BACKTRACK_PROMPT, STAGE2A_AUTOPSY_PROMPT, STAGE2A_BOXLOOP_V2_PROMPT,
    STAGE2A_CONSORTIUM_CHARTER_PROMPT, STAGE2A_G1_AUTOPSY_PROMPT, STAGE2A_G1_REPAIR_PROMPT,
    STAGE2A_MECH_CRITIC_PROMPT, STAGE2A_PROMPT, STAGE2A_REPAIR_PROMPT, STAGE2B_PROMPT,
    STAGE3_REPAIR_PROMPT, STAGE4B_SYNC_PROMPT, STAGE4_REPAIR_PROMPT,
    STAGE5_BLOCKED_DIAGNOSTIC_PROMPT, STAGE5_COLD_READER_PROMPT, STAGE5_PUBLISH_PROMPT,
)
from v3.snapshots import (
    _ignore_symlinks, _issue_targets_lever, _norm_lever_key, _parse_critic_verdict, _rmtree_safe, _to_float_safe,
    build_per_lever_audit_summary, compute_exact_total_cost, evaluate_repair_progress,
    extract_contract_policy_levers, extract_json_object, merge_specialist_issues,
    restore_workspace_snapshot, save_workspace_snapshot, score_workspace_state, write_study_ledger,
)

CHECKPOINTS = ("calibration_review", "policy")
STOP_AFTER_POINTS = ("intake", "consortium", "calibration_review")
_CATASTROPHIC_CAL_CODES = frozenset({
    "FIT_AMPLITUDE_COLLAPSE", "TAIL_EXPLOSION", "SOLVER_NON_CONSERVATION", "NEGATIVE_TRAIN_R2",
    "CONV_RHAT", "CONV_WALL_STOP", "STALE_CALIBRATION_MISMATCH", "SURROGATE_FIDELITY", "CALIBRATION_STATUS_FAILED", "NUM_STEP_HALVING",
    "BURNIN_NON_EQUILIBRIUM", "PHYSICAL_ORDERING_VIOLATION", "CONTRACTED_SWEEP_ZERO_VARIANCE",
    "COUPLING_FAIL", "REPRO_FAIL", "STACKING_COLLAPSE",
    "POST_FREEZE_BOLTON", "TREATED_BILLED_MISMATCH", "INTERVENTION_CONTRACT_INVALID",
})


@contextlib.contextmanager
def _scoped_run_proc_token_env(token: str) -> Iterator[None]:
    """Ensure injected runners without `extra_env` still tag child processes with `_V3_RUN_PROC_TOKEN`."""
    prev = os.environ.get("_V3_RUN_PROC_TOKEN")
    os.environ["_V3_RUN_PROC_TOKEN"] = token
    try:
        yield
    finally:
        if prev is None:
            os.environ.pop("_V3_RUN_PROC_TOKEN", None)
        else:
            os.environ["_V3_RUN_PROC_TOKEN"] = prev
_SCOPED_TOLERABLE_CODES = frozenset({"PIVOTAL_TARGET_MISS", "STAGE2A_STATUS_NOT_READY"})
_SYNTH_FOLD_ESS_RE = re.compile(r"synthetic|recovery|\bsbc\b|\bfold\b|rolling|\bcv\b|pilot|benchmark", re.I)
_CRASHED_NAN_RE = re.compile(r"non-?finite|\bnan\b|malformed|crashed|degenerate\s*=\s*true|missing finite posterior ess", re.I)
_ESS_NUM_RE = re.compile(r"ess\s*[=:]\s*([0-9]+(?:\.[0-9]+)?)", re.I)
_BLINDING_CLAUSE_RE = re.compile(r"\b(?:blind\w*|exclud\w*|do\s+not\s+(?:consult|cite|use|fetch)|withhold\w*)\b", re.I)
_BG_WAIT_PHRASES = ("still running in the background", "running in the background", "background process", "when they finish i'll", "when it finishes i'll")
_FIT_AMPLITUDE_DIRECTIVE = (
    "\n\n## FIT_AMPLITUDE_COLLAPSE Structural Directive (Mandatory)\n"
    "`FIT_AMPLITUDE_COLLAPSE` fired because a phase-sensitive deterministic fit flattened cyclic/stochastic trajectories "
    "toward the time mean. Replace the phase-sensitive deterministic likelihood with a stochastic / SMC process-noise "
    "likelihood (e.g., `v3.lib.calib.run_smc_likelihood` or an equivalent particle-filter / state-space process-noise "
    "likelihood) so endogenous amplitude and timing variability are preserved rather than smoothed out.\n"
)


@dataclass
class V3Config:
    app_dir: Path
    log_dir: Path
    builder: str = "claude"
    builder_model: str = "claude-fable-5-2"
    critic: str = "codex"
    critic_model: str = DEFAULT_CODEX_MODEL
    critic_fallback_model: str | None = DEFAULT_CODEX_FALLBACK_MODEL
    mode: str = "standard"
    consortium_boxloop: bool | None = None
    consortium_timeout_s: int | None = None
    enable_consortium_b_fallback: bool = True
    enable_upfront_lab: bool = True
    max_upfront_lab_rounds: int = 1
    stop_after: str | None = None
    compute_mode: str = "auto"
    compute_cap_core_hours: float | None = None
    max_cal_repairs: int = 4
    max_verify_repairs: int = 3
    idle_timeout_s: int = 480
    run_deadline_s: int | None = None
    max_budget_usd: float | None = None
    enforce_budget_caps: bool = False
    enable_holdout_seal: bool = True
    enable_g1_structural_autopsy: bool = False
    diminishing_returns_rel_tol: float = 0.05
    allow_unreviewed_publish: bool = False
    enable_stage125_gate: bool = True
    enable_stage2a5_mech_gate: bool = True
    enable_stage5_cold_reader: bool = True
    consolidate_stage2a5_repairs: bool | None = True
    export_docx: bool = False
    repro_timeout_s: int = 420
    extra_pythonpath: str | None = None
    snapshot_dir: Path | None = None
    state_dir: Path | None = None
    launcher: str | None = None
    resume_from: str | None = None
    prepared_intake: bool = False
    acquire_cache_mode: str = ""
    acquire_cache_dir: Path | None = None
    local_data_dir: Path | None = None
    local_data_exclude_regex: str | None = None
    local_data_exclude_ids: tuple[str, ...] = ()
    pre_access_holdout_seal: Path | str | dict[str, Any] | None = None
    intervention_contract: Path | str | None = None


@dataclass
class _RunContext:
    instruction: str
    t_start: float
    is_deep: bool
    budget_scale: float
    comp_st: dict[str, Any]
    cloud_addendum: str


@dataclass
class _CalibrationState:
    verification: dict[str, Any]
    stop_reason: str
    timed_out: bool
    session: str
    claims: dict[str, str]
    consortium: dict[str, Any]
    review: dict[str, Any] = field(default_factory=dict)
    visual_verdict: str | None = None
    mechanistic_verdict: str | None = None
    n_high: int = 0
    review_cost_usd: float = 0.0


class V3Orchestrator:
    """Executes the full 5-stage (+ Stage 1.5/2a Consortium Box's Loop + Stage 2a.5) v3 pipeline."""

    def __init__(
        self, config: V3Config, *,
        builder_runner: Callable[..., dict[str, Any]] | None = None,
        critic_runner: Callable[..., dict[str, Any]] | None = None,
        peer_runner: Callable[..., dict[str, Any]] | None = None,
        verify_runner: Callable[..., dict[str, Any]] | None = None,
    ) -> None:
        self.cfg = config
        self.app_dir, self.log_dir = config.app_dir.resolve(), config.log_dir.resolve()
        self._ephemeral_state = config.state_dir is None
        if config.state_dir is not None:
            self.state_dir = config.state_dir.resolve()
        else:
            self.state_dir = Path(tempfile.mkdtemp(prefix="v3_state_")).resolve()
            os.chmod(self.state_dir, 0o700)
        if config.acquire_cache_dir is not None:
            validate_cache_dir(
                config.acquire_cache_dir,
                forbidden_dirs=(self.app_dir, self.log_dir, self.state_dir),
            )
        self.snap_dir = (config.snapshot_dir or (self.state_dir / "verified_snapshot")).resolve()
        self._builder_runner, self._critic_runner = builder_runner, critic_runner
        self._peer_runner, self._verify_runner = peer_runner, verify_runner
        self._run_proc_token: str = f"v3run_{os.getpid()}_{time.time_ns()}_{secrets.token_hex(4)}"
        self._stage_extra_env: dict[str, str] = {}
        self._builder_cum_cost_usd = self._builder_reported_cum_usd = self._builder_last_cap_usd = 0.0
        self._run_t0: float = 0.0
        self._run_deadline_mono: float | None = None
        self._final_meta_written = self._seal_active = False
        self._ic_lock_active = False
        self._ic_intake_resolved = False
        self._critic_mutations: list[dict[str, Any]] = []
        self._repair_progress_log: list[dict[str, Any]] = []
        self._seal_mgr = HoldoutSealManager(self.app_dir, self.state_dir)
        self._g1_repair_status, self._publication_status = "not_needed", "pending"
        self._last_checkpoint: str | None = None
        self._stage125_summary: dict[str, Any] = {}
        self._acquire_cache_summary: dict[str, Any] = {}
        self._evidence_cutoff_year: int | None = None
        self._prior_attempt_stages: list[dict[str, Any]] = []
        self._prior_attempt_cost_usd: float = 0.0
        self._stages_lock, self._meta_lock = threading.Lock(), threading.Lock()
        self.stages: list[dict[str, Any]] = []

    def _reset_builder_cost_window(self) -> None:
        self._builder_cum_cost_usd = self._builder_reported_cum_usd = self._builder_last_cap_usd = 0.0

    def _remaining_run_s(self) -> float | None:
        return None if self._run_deadline_mono is None else max(0.0, self._run_deadline_mono - time.monotonic())

    def _clamp_stage_timeout(self, requested_s: int | None = None, *, reserve_s: int = 120, min_s: int = 60) -> int | None:
        rem = self._remaining_run_s()
        if rem is None:
            return int(requested_s) if (requested_s is not None and int(requested_s) > 0) else None
        avail = max(1, int(rem - reserve_s)) if rem > reserve_s else max(1, int(rem))
        return avail if (requested_s is None or int(requested_s) <= 0) else max(1, min(int(requested_s), avail))

    def _cal_stage_timeout(self, *, max_share_of_run: float = 0.25, downstream_reserve_share: float = 0.35, min_floor_s: int = 900) -> int | None:
        """Per-stage soft wall-clock cap on long runs (>=3600s) protecting downstream Stage 2b-5 runway."""
        dl, rem = self.cfg.run_deadline_s, self._remaining_run_s()
        if dl is None or dl < 3600 or rem is None:
            return None
        cap_share, cap_res = int(round(float(dl) * max_share_of_run)), int(round(rem - float(dl) * downstream_reserve_share))
        if cap_res < min_floor_s:
            return max(300, min(min_floor_s, int(rem - 120))) if rem > 420 else None
        return max(min_floor_s, min(cap_share, cap_res))

    def _has_stage2a5_budget(self, *, min_reserve_share: float = 0.35) -> bool:
        rem = self._remaining_run_s()
        if rem is None:
            return True
        dl = self.cfg.run_deadline_s
        min_reserve = max(480.0, float(dl) * float(min_reserve_share)) if (dl is not None and dl >= 3600) else 480.0
        return rem > min_reserve

    def _pivotal_backtrack_timeout(self) -> int | None:
        """Timeout floor (>=2400s when rem > 0.25 * run_deadline_s) protecting stage2a5_pivotal_backtrack."""
        dl, rem = self.cfg.run_deadline_s, self._remaining_run_s()
        if dl is None or dl < 3600 or rem is None:
            return None
        base = self._cal_stage_timeout(max_share_of_run=0.22, downstream_reserve_share=0.25, min_floor_s=2400)
        if rem > 0.25 * float(dl):
            floor_cap = max(1, int(rem - 120))
            return min(floor_cap, max(2400, int(base or 2400)))
        return base

    def _locked_contract_path(self) -> Path:
        return self.state_dir / "sealed_vault" / "decision_contract_locked.yaml"

    def _locked_intervention_contract_path(self) -> Path:
        return self.state_dir / "sealed_vault" / "intervention_contract_locked.yaml"

    @staticmethod
    def _reject_symlink_ancestors(raw: Path, label: str) -> None:
        cur = raw if raw.is_absolute() else (Path.cwd() / raw)
        mac_sys_links = frozenset({"/var", "/tmp", "/etc"})
        while True:
            if cur.is_symlink() and str(cur) not in mac_sys_links:
                raise ValueError(f"{label} must not be or traverse a symlink: {raw}")
            if cur.parent == cur:
                break
            cur = cur.parent

    def _ic_lock_sha256(self) -> str:
        lp = self._locked_intervention_contract_path()
        if lp.is_symlink():
            return "SYMLINK_INVALID"
        if lp.is_file():
            try:
                return hashlib.sha256(lp.read_bytes()).hexdigest()
            except OSError:
                return "UNREADABLE_INVALID"
        if lp.exists():
            return "NONFILE_INVALID"
        return ""

    def _active_locked_ic_path(self) -> Path | None:
        lp = self._locked_intervention_contract_path()
        if self._ic_lock_active or lp.exists() or lp.is_symlink():
            return lp
        return None

    def _stage_and_lock_intervention_contract(
        self,
        validated_local: Path | None = None,
        *,
        pre_seal_cfg: dict[str, Any] | None = None,
    ) -> dict[str, Any] | None:
        """Stage optional shared `intervention_contract.yaml` into workspace, validate schema, and lock an immutable copy."""
        src: Path | None = None
        explicit = self.cfg.intervention_contract is not None
        if explicit:
            raw = Path(self.cfg.intervention_contract).expanduser()  # type: ignore[arg-type]
            self._reject_symlink_ancestors(raw, "intervention_contract")
            if not raw.is_file():
                raise FileNotFoundError(f"intervention_contract not found: {raw}")
            src = raw.resolve()
        else:
            ws_cand = self.app_dir / "intervention_contract.yaml"
            if ws_cand.is_symlink():
                raise ValueError(f"Workspace intervention_contract.yaml must not be a symlink: {ws_cand}")
            if ws_cand.is_dir():
                raise ValueError(f"Workspace intervention_contract.yaml must be a regular file, not a directory: {ws_cand}")
            if ws_cand.is_file():
                src = ws_cand.resolve()
            elif validated_local is not None:
                loc_cand = validated_local / "intervention_contract.yaml"
                if loc_cand.is_symlink():
                    raise ValueError(f"local_data_dir intervention_contract.yaml must not be a symlink: {loc_cand}")
                if loc_cand.is_file():
                    blocked = False
                    if (self.cfg.local_data_exclude_regex and str(self.cfg.local_data_exclude_regex).strip()) or self.cfg.local_data_exclude_ids:
                        from v3.lib.acquire import EvidenceStore
                        probe_store = EvidenceStore(
                            self.app_dir / "data_collected",
                            exclude_title_regex=self.cfg.local_data_exclude_regex,
                            exclude_ids=self.cfg.local_data_exclude_ids,
                        )
                        raw_txt = loc_cand.read_bytes()[:1_048_576].decode("utf-8", errors="ignore")
                        if probe_store._is_blocked("intervention_contract.yaml", loc_cand.name) or probe_store._is_blocked(raw_txt):
                            blocked = True
                    if not blocked and isinstance(pre_seal_cfg, dict):
                        seal_wrap = {"holdout_seal": pre_seal_cfg}
                        if verifier._matches_seal_quarantine("intervention_contract.yaml", seal_wrap) or verifier._matches_seal_quarantine("local_inputs/intervention_contract.yaml", seal_wrap):
                            blocked = True
                    if not blocked:
                        src = loc_cand.resolve()
        if src is None:
            self._ic_intake_resolved = True
            return None
        try:
            raw_bytes = src.read_bytes()
            doc = verifier._load_yaml_strict_unique(raw_bytes.decode("utf-8"))
        except Exception as exc:
            raise ValueError(f"intervention_contract.yaml parse error ({src}): {exc}") from exc
        ic_hard, _, summary = verifier.validate_intervention_contract_doc(doc)
        if ic_hard:
            raise ValueError("; ".join(ic_hard))
        dst_ws = self.app_dir / "intervention_contract.yaml"
        if dst_ws.is_symlink():
            raise ValueError(f"Workspace intervention_contract.yaml must not be a symlink: {dst_ws}")
        if dst_ws.is_dir():
            raise ValueError(f"Workspace intervention_contract.yaml must not be a directory: {dst_ws}")
        if not dst_ws.exists() or dst_ws.resolve() != src:
            shutil.copy2(src, dst_ws)
        dst_lock = self._locked_intervention_contract_path()
        if dst_lock.is_symlink():
            raise ValueError(f"Locked intervention contract path must not be a symlink: {dst_lock}")
        dst_lock.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_lock = tempfile.mkstemp(prefix=".ic_lock_", suffix=".tmp", dir=str(dst_lock.parent))
        try:
            with os.fdopen(fd, "wb") as fh:
                fh.write(raw_bytes)
            os.replace(tmp_lock, dst_lock)
        except Exception:
            Path(tmp_lock).unlink(missing_ok=True)
            raise
        self._ic_lock_active = True
        self._ic_intake_resolved = True
        return summary

    def _format_intervention_contract_note(self) -> str:
        ws_p = self.app_dir / "intervention_contract.yaml"
        if not ws_p.is_file() or ws_p.is_symlink():
            return ""
        try:
            doc = verifier._load_yaml_strict_unique(ws_p.read_text(encoding="utf-8"))
        except Exception:
            return ""
        _, ic_warn, summary = verifier.validate_intervention_contract_doc(doc)
        levers = summary.get("active_lever_ids") or summary.get("lever_ids") or []
        phase = str(summary.get("study_phase") or "standard")
        cid = str(summary.get("contract_id") or "").strip()
        lines = [
            "\n\n## Shared Intervention Contract Active (`intervention_contract.yaml`)",
            f"A host-locked shared `intervention_contract.yaml` ({cid or 'unnamed'}, `study_phase={phase}`, "
            f"{len(levers)} active lever(s): {', '.join(levers)}) is present in the workspace.",
            "- Inherit its `interventions` eligibility denominators, unit-cost bases, coverage targets, delivery durations, "
            "and `economic_basis` (perspectives, horizon, discounting) verbatim in `decision_contract.yaml` and policy/costing code "
            "(do NOT edit `intervention_contract.yaml`; document any sensitivity deviations separately).",
        ]
        if phase == "phase2_unblinded_recalibration":
            anchors = summary.get("unblinded_anchors") or []
            lines.append(
                f"- **Phase-2 Unblinded Recalibration Handoff:** Condition full Bayesian calibration jointly on historical data "
                f"and the declared unblinded anchors ({', '.join(str(a) for a in anchors)}), propagating updated posterior uncertainty "
                "into policy forecasts and labeling all outputs explicitly as unblinded post-falsification recalibrations "
                "(NEVER claim single-look blinded validation for the anchors used in fitting)."
            )
        elif phase == "phase1_blinded_falsification":
            lines.append(
                "- **Phase-1 Blinded Falsification:** Evaluate the frozen posterior ONCE against the sealed holdout/trial; "
                "if falsified, report honestly without post-unlock refitting or ad-hoc multipliers (defer recalibration to a dedicated Phase-2 run)."
            )
        if ic_warn:
            lines.append(f"- **Scope Advisory:** {ic_warn[0]}")
        return "\n".join(lines) + "\n"

    def _lock_intake_contract(self) -> None:
        dst, src = self._locked_contract_path(), self.app_dir / "decision_contract.yaml"
        if dst.is_file() or not src.is_file() or src.is_symlink():
            return
        try:
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
        except OSError:
            pass

    def _active_claim_metadata(self) -> dict[str, dict[str, Any]]:
        locked = self._locked_contract_path()
        src = locked if (locked.is_file() and not locked.is_symlink()) else (self.app_dir / "decision_contract.yaml")
        meta = claim_review.read_claim_metadata(src)
        if not meta:
            return {}
        man_p = self.app_dir / "data_collected" / "manifest.json"
        if man_p.is_file() and not man_p.is_symlink():
            verified_files, _, _ = verifier._collect_verified_manifest_files(self.app_dir)
            doc: dict[str, Any] = {}
            if self._seal_active and src.is_file() and not src.is_symlink():
                try:
                    import yaml as _yaml
                    loaded = _yaml.safe_load(src.read_text(encoding="utf-8"))
                    if isinstance(loaded, dict):
                        doc = loaded
                except Exception:
                    pass
            for entry in meta.values():
                vdfs = [
                    norm for df in (entry.get("data_files") or [])
                    if (norm := verifier._normalize_rel_data_path(df))
                    and (norm in verified_files or (self._seal_active and verifier._matches_seal_quarantine(norm, doc)))
                ]
                entry["verified_data_files"] = vdfs
                entry["has_empirical_origin"] = bool(vdfs or (entry.get("bib_refs") or []))
        return meta

    def _write_meta_atomic(self, meta: dict[str, Any]) -> None:
        payload = json.dumps(meta, indent=2)
        with self._meta_lock:
            for dst_dir in (self.app_dir, self.log_dir):
                try:
                    dst_dir.mkdir(parents=True, exist_ok=True)
                    fd, tmp = tempfile.mkstemp(prefix=".v3_meta_", suffix=".tmp", dir=str(dst_dir))
                    try:
                        with os.fdopen(fd, "w", encoding="utf-8") as fh:
                            fh.write(payload)
                        os.replace(tmp, dst_dir / "v3_run_meta.json")
                    except Exception:
                        Path(tmp).unlink(missing_ok=True)
                except OSError:
                    pass

    def _write_claim_review_files(self, review: dict[str, Any]) -> None:
        prov_doc = verifier._safe_read_json(self.app_dir / "output" / "claim_provenance.json")
        ans_doc = verifier._safe_read_json(self.app_dir / "output" / "answer.json")
        claim_review.enrich_claim_polarities(
            review,
            provenance_doc=prov_doc if isinstance(prov_doc, dict) else None,
            answer_doc=ans_doc if isinstance(ans_doc, dict) else None,
        )
        raw = json.dumps(review, indent=2)
        try:
            self.log_dir.mkdir(parents=True, exist_ok=True)
            (self.log_dir / "claim_review.json").write_text(raw, encoding="utf-8")
            out_p = self.app_dir / "output" / "claim_review.json"
            out_p.parent.mkdir(parents=True, exist_ok=True)
            if not out_p.parent.is_symlink():
                if out_p.is_symlink():
                    out_p.unlink()
                out_p.write_text(raw, encoding="utf-8")
        except OSError:
            pass

    def _load_pre_access_seal_cfg(self, validated_local: Path | None = None) -> dict[str, Any] | None:
        raw_src = self.cfg.pre_access_holdout_seal
        if isinstance(raw_src, dict):
            if not raw_src:
                raise ValueError("pre_access_holdout_seal mapping must not be empty")
            if "holdout_seal" in raw_src:
                inner = raw_src["holdout_seal"]
                if not isinstance(inner, dict) or not inner:
                    raise ValueError("pre_access_holdout_seal['holdout_seal'] must be a non-empty mapping")
                cfg = inner
            else:
                cfg = raw_src
            return dict(cfg)
        cand: Path | None = None
        if isinstance(raw_src, (str, Path)) and str(raw_src).strip():
            p = Path(raw_src).expanduser()
            if p.is_symlink() or (p.parent.exists() and (p.parent.resolve() / p.name) != p.resolve()):
                raise ValueError(f"pre_access_holdout_seal must not be a symlink: {p}")
            if not p.is_file():
                raise FileNotFoundError(f"pre_access_holdout_seal not found: {p}")
            cand = p
        elif validated_local is not None:
            auto_p = validated_local / "holdout_seal.yaml"
            if auto_p.is_symlink():
                raise ValueError(f"Auto-detected holdout_seal.yaml must not be a symlink: {auto_p}")
            if auto_p.is_file():
                cand = auto_p
        if cand is None:
            return None
        from v3.holdout_seal import _load_yaml_strict_unique as _load_seal_yaml_strict
        loaded = _load_seal_yaml_strict(cand.read_text(encoding="utf-8"))
        if not isinstance(loaded, dict):
            raise ValueError(f"pre_access_holdout_seal must be a YAML/JSON mapping: {cand}")
        if "holdout_seal" in loaded:
            inner = loaded["holdout_seal"]
            if not isinstance(inner, dict) or not inner:
                raise ValueError(f"pre_access_holdout_seal['holdout_seal'] must be a non-empty mapping: {cand}")
            cfg = inner
        else:
            cfg = loaded
        if not cfg:
            raise ValueError(f"pre_access_holdout_seal must not be empty: {cand}")
        return dict(cfg)

    def _flush_partial_meta(self, *, status: str = "in_progress", **details: Any) -> dict[str, Any]:
        with self._stages_lock:
            stages_copy = list(self.stages)
        b_cost, c_cost, t_cost = compute_exact_total_cost(stages_copy, self.cfg.builder)
        seal_led = self._seal_mgr.load_ledger()
        meta = {
            "version": __version__, "status": status, "resumed_from": self.cfg.resume_from,
            "last_checkpoint": self._last_checkpoint, "mode": self.cfg.mode, "launcher": self.cfg.launcher,
            "seal_status": seal_led.get("seal_status", "not_configured"), "holdout_looks": int(seal_led.get("holdout_looks", 0)),
            "g1_repair_status": self._g1_repair_status, "stage125_data_gate": dict(self._stage125_summary),
            "acquire_cache": dict(self._acquire_cache_summary),
            "publication_status": self._publication_status,
            "builder": f"{self.cfg.builder}:{self.cfg.builder_model}",
            "critic": f"{self.cfg.critic}:{self.cfg.critic_model}",
            "critic_fallback_model": self.cfg.critic_fallback_model,
            "total_seconds": round(time.monotonic() - self._run_t0, 1) if self._run_t0 > 0 else 0.0,
            "builder_cost_usd": b_cost, "critic_cost_usd": c_cost, "total_cost_usd": t_cost,
            "prior_attempt_cost_usd": round(self._prior_attempt_cost_usd, 4),
            "prior_attempt_stages": list(self._prior_attempt_stages),
            "cumulative_cost_including_prior_attempts_usd": round(t_cost + self._prior_attempt_cost_usd, 4),
            "total_input_tokens": sum(int(s.get("input_tokens") or 0) for s in stages_copy),
            "total_cached_tokens": sum(int(s.get("cached_tokens") or 0) for s in stages_copy),
            "total_output_tokens": sum(int(s.get("output_tokens") or 0) for s in stages_copy),
            "critic_mutations": list(self._critic_mutations),
            "repair_progress_log": list(self._repair_progress_log),
            **details,
            "stages": stages_copy,
        }
        self._write_meta_atomic(meta)
        return meta

    def _score_workspace_state(self, vrep: dict[str, Any], *, n_high_critiques: int = 0) -> dict[str, Any]:
        return score_workspace_state(self.app_dir, vrep, n_high_critiques=n_high_critiques)

    def _handle_critic_mutations(
        self, critic_results: list[tuple[str, dict[str, Any]]], *, stage_label: str, restore_from_snapshot: bool,
    ) -> list[str]:
        mutated: list[str] = []
        for cname, res in critic_results:
            if files := [str(f) for f in (res.get("read_only_mutations") or []) if f]:
                mutated.extend(files)
                self._critic_mutations.append({"stage": stage_label, "critic": cname, "files": files})
        if not mutated:
            return []
        uniq = sorted(set(mutated))
        print(f"[v3] SECURITY/INTEGRITY: read-only critic mutated {len(uniq)} file(s) during {stage_label}: {uniq[:5]}; restoring...", flush=True)
        if restore_from_snapshot:
            self._restore_snapshot()
        return uniq

    def _builder_cap(self, base_usd: float, budget_scale: float, *, min_headroom: float = 4.0) -> float:
        cap = max(round(base_usd * budget_scale, 2), round(max(self._builder_cum_cost_usd + min_headroom, self._builder_last_cap_usd), 2))
        self._builder_last_cap_usd = cap
        return cap

    def _find_output_pngs(self, cal_only: bool = False) -> list[str]:
        out_d = self.app_dir / "output"
        if not out_d.is_dir():
            return []
        pngs = sorted(out_d.glob("*.png"))
        if cal_only:
            pngs = [p for p in pngs if re.search(r"cal|fit|holdout|credib|bench|fig1|fig2", p.name, re.I)] or pngs[:2]
        return [str(p) for p in pngs[:6]]

    def _hash_locked_files(self, root: Path | None = None, *, include_publication: bool = False) -> dict[str, str]:
        return handoff.artifact_hashes(root or self.app_dir, include_brief=include_publication)

    def _can_publish_with_caveats(self, vrep: dict[str, Any]) -> bool:
        if vrep.get("ok"):
            return True
        req = (
            "model/reproduce.py", "output/model_spec.yaml", "output/bibliography.json", "output/calibration.json",
            "output/calibration_fit.csv", "output/scenarios.csv", "output/sensitivity.json", "output/answer.json", "output/report.md",
        )
        if not all((p := self.app_dir / r).is_file() and not p.is_symlink() and p.stat().st_size > 0 for r in req):
            return False
        hfs = [str(x) for x in (vrep.get("hard_failures") or [])]
        if not hfs:
            return True
        raw_codes = vrep.get("hard_codes")
        codes = [str(c) for c in raw_codes] if (isinstance(raw_codes, list) and len(raw_codes) == len(hfs)) else [verifier.classify_hard_failure_code(hf) for hf in hfs]
        allowed = set(verifier.CAVEAT_PUBLISHABLE_CODES)
        if "CONV_ESS" in codes and self._conv_ess_soft_eligible(vrep):
            allowed.add("CONV_ESS")
        return all(c in allowed for c in codes)

    def _save_snapshot(self, target_dir: Path | None = None, *, checkpoint: dict[str, Any] | None = None) -> None:
        save_workspace_snapshot(self.app_dir, target_dir or self.snap_dir, checkpoint=checkpoint)

    def _restore_snapshot(self, source_dir: Path | None = None, *, exact: bool = False) -> bool:
        return restore_workspace_snapshot(self.app_dir, source_dir or self.snap_dir, exact=exact, seal_mgr=self._seal_mgr if self.cfg.enable_holdout_seal else None)

    def _record_stage(self, tag: str, res: dict[str, Any], *, role: str, session_id: str | None = None, cumulative_session: bool = False) -> None:
        raw_cost = float(res.get("cost_usd") or 0.0)
        eff_sid = res.get("claude_session_id") or session_id
        with self._stages_lock:
            extra_cost: dict[str, Any] = {}
            if cumulative_session and eff_sid:
                skey = (role, str(eff_sid))
                prior_max = 0.0
                prior_est = 0.0
                for prev in self.stages:
                    if prev.get("cumulative_session") and prev.get("role") == role and str(prev.get("claude_session_id") or prev.get("session_id") or "") == skey[1]:
                        pc = float(prev.get("cost_usd") or 0.0)
                        if prev.get("cost_estimated"):
                            prior_est += pc
                        else:
                            prior_max, prior_est = max(prior_max, pc), 0.0
                if res.get("cost_estimated"):
                    marginal_cost = max(0.0, round(raw_cost, 4))
                    sess_cum = round(prior_max + prior_est + raw_cost, 4)
                else:
                    # Marginal delta relative to prior exact cumulative total for this session
                    marginal_cost = max(0.0, round(raw_cost - (prior_max + prior_est), 4))
                    sess_cum = round(max(prior_max, raw_cost), 4)
                extra_cost["stage_cost_usd"] = marginal_cost
                extra_cost["session_cumulative_cost_usd"] = sess_cum
            else:
                extra_cost["stage_cost_usd"] = max(0.0, round(raw_cost, 4))
            rec = {"stage": tag, "role": role, "session_id": session_id, "cumulative_session": cumulative_session, **{k: v for k, v in res.items() if k != "final_text"}, **extra_cost}
            self.stages.append(rec)
        if self._run_t0 > 0:
            self._flush_partial_meta(status="in_progress")

    def _record_decision(self, gate: str, decision: str, *, reason: str = "", inputs: dict[str, Any] | None = None, candidate: dict[str, Any] | None = None) -> None:
        try:
            self.log_dir.mkdir(parents=True, exist_ok=True)
            _, _, tot_cost = compute_exact_total_cost(self.stages, self.cfg.builder)
            rec = {
                "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "gate": gate, "decision": decision, "reason": reason,
                "elapsed_s": round(time.monotonic() - self._run_t0, 2) if self._run_t0 > 0 else 0.0,
                "total_cost_usd": tot_cost, "inputs": inputs or {}, "candidate": candidate or {},
            }
            with (self.log_dir / "decision_trace.jsonl").open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, default=str) + "\n")
        except OSError:
            pass

    def _resolve_cli_budget(self, stage_budget: float | None, *, force_budget: bool = False) -> float | None:
        if force_budget and stage_budget is not None:
            sb = float(stage_budget)
            return min(sb, float(self.cfg.max_budget_usd)) if self.cfg.max_budget_usd is not None else sb
        if self.cfg.max_budget_usd is not None:
            return float(self.cfg.max_budget_usd)
        return float(stage_budget) if (self.cfg.enforce_budget_caps and stage_budget is not None) else None

    def _inject_compute_telemetry(self, tag: str, prompt: str, eff_timeout_s: int | None) -> str:
        if not tag.startswith(("stage2a", "stage2b")) or "[COMPUTE TELEMETRY:" in prompt:
            return prompt
        rem_s = self._remaining_run_s()
        try:
            cpus = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else int(os.cpu_count() or 2)
        except OSError:
            cpus = int(os.cpu_count() or 2)
        parts = ([f"~{max(1, int(round(rem_s / 60.0)))}m remaining in run"] if rem_s is not None else []) + (
            [f"stage cap ~{max(1, int(round(eff_timeout_s / 60.0)))}m"] if eff_timeout_s is not None else []
        ) + [f"{max(1, cpus)} CPU cores"]
        return (
            f"[COMPUTE TELEMETRY: {'; '.join(parts)}. Falsify cheaply before certifying expensively: "
            "verify mechanism/endpoint/scale behavior and test candidate repairs on a fast probe before launching a full "
            "production sweep, reuse unchanged posteriors, and parallelize independent folds via `v3.lib.calib.run_parallel()`.]\n\n"
            + prompt
        )

    @staticmethod
    def _format_local_inputs_inventory(ingested: list[dict[str, Any]], *, max_listed: int = 40) -> str:
        """Render a concise Stage-1 prompt inventory of user-supplied local papers & datasets."""
        if not ingested:
            return ""
        total_bytes = sum(int(item.get("bytes") or 0) for item in ingested)

        def _fmt_sz(n: int) -> str:
            if n >= 1_048_576:
                return f"{n / 1_048_576:.1f} MB"
            if n >= 1024:
                return f"{n / 1024:.1f} KB"
            return f"{n} B"

        lines = [
            "\n\n## User-Supplied Local Papers & Datasets (Pre-Ingested)",
            f"{len(ingested)} file(s) ({_fmt_sz(total_bytes)} total) were pre-ingested into `data_collected/` and registered in `data_collected/manifest.json`:",
        ]
        for item in ingested[:max_listed]:
            fn = str(item.get("filename") or "").strip()
            sz = _fmt_sz(int(item.get("bytes") or 0))
            if fn:
                lines.append(f"- `data_collected/{fn}` ({sz})")
        if len(ingested) > max_listed:
            lines.append(f"- ... (+{len(ingested) - max_listed} more file(s); inspect `data_collected/manifest.json`)")
        lines.append(
            "Treat these user-supplied papers and datasets as primary evidence: inspect tabular datasets directly in Python, "
            "extract text and structured tables from PDF papers via `extract_pdf_text_and_tables(...)`, reconcile them in "
            "`data_collected/data_forensics.md`, and cite them in `decision_contract.yaml` and `output/bibliography.json`."
        )
        return "\n".join(lines) + "\n"

    @staticmethod
    def _validate_local_data_dir(raw_local: str | Path, *, app_dir: Path) -> Path:
        raw = Path(raw_local).expanduser()
        if raw.is_symlink():
            raise ValueError(f"local_data_dir must not be a symlink: {raw}")
        if not raw.exists() or not raw.is_dir():
            raise ValueError(f"local_data_dir must exist and be a directory: {raw}")
        local_res = raw.resolve()
        app_res = app_dir.resolve()
        data_res = (app_res / "data_collected").resolve()
        if (
            local_res == data_res
            or local_res == app_res
            or data_res in local_res.parents
            or local_res in data_res.parents
            or app_res in local_res.parents
        ):
            raise ValueError(
                f"local_data_dir ({local_res}) must not overlap workspace ({app_res}) or data_collected ({data_res})"
            )
        return local_res

    def _summarize_acquire_cache_telemetry(self) -> dict[str, Any]:
        """Aggregate Stage-1 HTTP cache hits/misses (L1, Azure L2, live, Wayback) from event log + manifest.json."""
        data_dir = self.app_dir / "data_collected"
        summary: dict[str, Any] = {
            "mode": str(self.cfg.acquire_cache_mode or os.environ.get("MA_ACQUIRE_CACHE") or "readwrite").strip(),
            "blob_account": str(os.environ.get("MA_ACQUIRE_BLOB_ACCOUNT") or "").strip(),
            "blob_prefix": str(os.environ.get("MA_ACQUIRE_BLOB_PREFIX") or "").strip(),
            "http_calls": 0,
            "l1_hits": 0,
            "l2_blob_hits": 0,
            "live_calls": 0,
            "wayback_calls": 0,
            "blob_errors": 0,
            "manifest_files": 0,
            "manifest_raw_http": 0,
            "manifest_from_cache": 0,
            "manifest_l2_blob": 0,
            "manifest_from_wayback": 0,
        }
        try:
            ws_tag = hashlib.sha256(str(data_dir.resolve()).encode("utf-8")).hexdigest()[:12]
            ev_path = Path(tempfile.gettempdir()) / f"v3_search_cache_{ws_tag}" / "http_cache_events.jsonl"
            if ev_path.is_file() and not ev_path.is_symlink():
                for raw_line in ev_path.read_text(encoding="utf-8", errors="ignore").splitlines():
                    raw_line = raw_line.strip()
                    if not raw_line:
                        continue
                    try:
                        ev = json.loads(raw_line)
                    except ValueError:
                        continue
                    if not isinstance(ev, dict):
                        continue
                    summary["http_calls"] += 1
                    tier = str(ev.get("tier") or ("l1" if ev.get("from_cache") else "live"))
                    if tier == "l2_blob":
                        summary["l2_blob_hits"] += 1
                    elif tier == "l1" or ev.get("from_cache"):
                        summary["l1_hits"] += 1
                    else:
                        summary["live_calls"] += 1
                    if ev.get("from_wayback"):
                        summary["wayback_calls"] += 1
                    if ev.get("mode"):
                        summary["mode"] = str(ev["mode"])
                    if ev.get("blob_account"):
                        summary["blob_account"] = str(ev["blob_account"])
                    if ev.get("blob_prefix"):
                        summary["blob_prefix"] = str(ev["blob_prefix"])
                    summary["blob_errors"] = max(summary["blob_errors"], int(ev.get("blob_errors") or 0))
        except OSError:
            pass
        man_p = data_dir / "manifest.json"
        if man_p.is_file() and not man_p.is_symlink():
            try:
                man = json.loads(man_p.read_text(encoding="utf-8", errors="ignore"))
                files = man if isinstance(man, list) else ((man.get("files") or man.get("datasets") or []) if isinstance(man, dict) else [])
                if isinstance(files, list):
                    summary["manifest_files"] = len(files)
                    for item in files:
                        if not isinstance(item, dict):
                            continue
                        if item.get("raw_http"):
                            summary["manifest_raw_http"] += 1
                        if item.get("from_cache") is True:
                            summary["manifest_from_cache"] += 1
                        if item.get("cache_tier") == "l2_blob":
                            summary["manifest_l2_blob"] += 1
                        if item.get("from_wayback") is True:
                            summary["manifest_from_wayback"] += 1
            except (OSError, ValueError):
                pass
        return summary

    def _acquire_cache_stage_env(self, tag: str) -> dict[str, str]:
        if self._seal_active:
            return {
                "MA_ACQUIRE_CACHE": "off",
                "MA_ACQUIRE_CACHE_LOCKED": "1",
                "V3_SEAL_ACTIVE": "1",
                "MA_ACQUIRE_CACHE_DIR": "",
                "MA_ACQUIRE_BLOB_ACCOUNT": "",
                "MA_ACQUIRE_BLOB_PREFIX": "",
            }
        mode = str(self.cfg.acquire_cache_mode or "").strip()
        if not tag.startswith(("stage1_", "stage125_")) or mode.lower() == "off":
            return {
                "MA_ACQUIRE_CACHE": "off",
                "MA_ACQUIRE_CACHE_LOCKED": "1",
                "MA_ACQUIRE_CACHE_DIR": "",
                "MA_ACQUIRE_BLOB_ACCOUNT": "",
                "MA_ACQUIRE_BLOB_PREFIX": "",
            }
        out: dict[str, str] = {
            "MA_ACQUIRE_FORBIDDEN_DIRS": os.pathsep.join([str(self.app_dir), str(self.log_dir), str(self.state_dir)]),
        }
        if mode:
            out["MA_ACQUIRE_CACHE"] = mode
        if self.cfg.acquire_cache_dir is not None:
            validated = validate_cache_dir(
                self.cfg.acquire_cache_dir,
                forbidden_dirs=(self.app_dir, self.log_dir, self.state_dir),
            )
            out["MA_ACQUIRE_CACHE_DIR"] = str(validated)
        return out

    def _call_builder(
        self, tag: str, prompt: str, *, resume: bool, budget: float | None = 12.0, timeout_s: int | None = None,
        cwd: Path | None = None, cfg_dir_override: Path | None = None, session_id: str = "builder_main",
        track_main_cap: bool = True, effort: str | None = None, force_budget: bool = False,
        disallowed_tools: Sequence[str] | None = None,
    ) -> dict[str, Any]:
        lp, run_cwd = self.log_dir / f"{tag}.log", (cwd or self.app_dir).resolve()
        eff_tmo = self._clamp_stage_timeout(timeout_s)
        prompt = self._inject_compute_telemetry(tag, prompt, eff_tmo)
        stage_env = {**self._stage_extra_env, **self._acquire_cache_stage_env(tag), "V3_STAGE_TAG": tag, "_V3_RUN_PROC_TOKEN": self._run_proc_token}
        eff_disallowed: list[str] = []
        if self._seal_active:
            eff_disallowed.extend(["WebFetch", "WebSearch"])
        for t in (disallowed_tools or ()):
            ts = str(t).strip()
            if ts and ts not in eff_disallowed:
                eff_disallowed.append(ts)
        if self._builder_runner is not None:
            kw: dict[str, Any] = {"tag": tag, "prompt": prompt, "resume": resume, "budget": budget, "timeout_s": eff_tmo}
            if cwd is not None and accepts_kwarg(self._builder_runner, "cwd"):
                kw["cwd"] = run_cwd
            if accepts_kwarg(self._builder_runner, "extra_env"):
                kw["extra_env"] = stage_env
            if effort is not None and accepts_kwarg(self._builder_runner, "effort"):
                kw["effort"] = effort
            if accepts_kwarg(self._builder_runner, "force_budget"):
                kw["force_budget"] = force_budget
            if eff_disallowed and accepts_kwarg(self._builder_runner, "disallowed_tools"):
                kw["disallowed_tools"] = tuple(eff_disallowed)
            if "extra_env" in kw:
                res = self._builder_runner(**kw)
            else:
                with _scoped_run_proc_token_env(self._run_proc_token):
                    res = self._builder_runner(**kw)
        elif self.cfg.builder == "claude":
            res = run_claude(
                prompt, model=self.cfg.builder_model, cwd=run_cwd, cfg_dir=cfg_dir_override or (self.state_dir / "claude_builder"),
                log_path=lp, resume=resume, read_only=False, max_budget_usd=self._resolve_cli_budget(budget, force_budget=force_budget),
                timeout_s=eff_tmo, idle_timeout_s=self.cfg.idle_timeout_s, effort=effort,
                disallowed_tools=tuple(eff_disallowed) if eff_disallowed else None, extra_env=stage_env,
            )
        else:
            res = run_codex(
                prompt, model=self.cfg.builder_model, fallback_model=self.cfg.critic_fallback_model if self.cfg.builder == "codex" else None,
                cwd=run_cwd, codex_home=cfg_dir_override or (self.state_dir / "codex_builder"), log_path=lp,
                resume=resume, read_only=False, timeout_s=eff_tmo, idle_timeout_s=self.cfg.idle_timeout_s, extra_env=stage_env,
            )
        eff_session_id = session_id
        if not resume and self.cfg.builder == "claude":
            with self._stages_lock:
                sid_seen = any(
                    s.get("role") == "builder" and s.get("cumulative_session") and s.get("session_id") == session_id
                    for s in self.stages
                )
                n_prev = len(self.stages)
            if sid_seen:
                eff_session_id = f"{session_id}_fresh_{n_prev}"
        self._record_stage(tag, res, role="builder", session_id=eff_session_id, cumulative_session=(self.cfg.builder == "claude"))
        if track_main_cap and (c_val := _to_float_safe(res.get("cost_usd"))) is not None and c_val > 0.0:
            if self.cfg.builder == "claude" and not res.get("cost_estimated"):
                self._builder_reported_cum_usd = max(self._builder_reported_cum_usd, c_val)
                self._builder_cum_cost_usd = max(self._builder_reported_cum_usd, c_val)
            else:
                self._builder_cum_cost_usd = round(self._builder_cum_cost_usd + c_val, 4)
        return res

    def _call_peer_builder(
        self, tag: str, prompt: str, *, cwd: Path, budget: float | None = 8.0, timeout_s: int | None = None,
        session_id: str = "consortium_B", force_budget: bool = False,
    ) -> dict[str, Any]:
        lp, run_cwd, peer = self.log_dir / f"{tag}.log", cwd.resolve(), self.cfg.critic
        eff_tmo = self._clamp_stage_timeout(timeout_s)
        stage_env = {**self._stage_extra_env, **self._acquire_cache_stage_env(tag), "V3_STAGE_TAG": tag, "_V3_RUN_PROC_TOKEN": self._run_proc_token}
        if self._peer_runner is not None:
            kw: dict[str, Any] = {"tag": tag, "prompt": prompt, "budget": budget, "timeout_s": eff_tmo}
            if accepts_kwarg(self._peer_runner, "cwd"):
                kw["cwd"] = run_cwd
            if accepts_kwarg(self._peer_runner, "extra_env"):
                kw["extra_env"] = stage_env
            if accepts_kwarg(self._peer_runner, "force_budget"):
                kw["force_budget"] = force_budget
            if "extra_env" in kw:
                res = self._peer_runner(**kw)
            else:
                with _scoped_run_proc_token_env(self._run_proc_token):
                    res = self._peer_runner(**kw)
        elif self._builder_runner is not None:
            kw = {"tag": tag, "prompt": prompt, "resume": False, "budget": budget, "timeout_s": eff_tmo}
            if accepts_kwarg(self._builder_runner, "cwd"):
                kw["cwd"] = run_cwd
            if accepts_kwarg(self._builder_runner, "extra_env"):
                kw["extra_env"] = stage_env
            if accepts_kwarg(self._builder_runner, "force_budget"):
                kw["force_budget"] = force_budget
            if "extra_env" in kw:
                res = self._builder_runner(**kw)
            else:
                with _scoped_run_proc_token_env(self._run_proc_token):
                    res = self._builder_runner(**kw)
        elif peer == "codex":
            res = run_codex(
                prompt, model=self.cfg.critic_model, fallback_model=self.cfg.critic_fallback_model, cwd=run_cwd,
                codex_home=self.state_dir / f"codex_{session_id}", log_path=lp, resume=False, read_only=False,
                timeout_s=eff_tmo, idle_timeout_s=self.cfg.idle_timeout_s, extra_env=stage_env,
            )
        else:
            res = run_claude(
                prompt, model=self.cfg.critic_model, cwd=run_cwd, cfg_dir=self.state_dir / f"claude_{session_id}",
                log_path=lp, resume=False, read_only=False, max_budget_usd=self._resolve_cli_budget(budget, force_budget=force_budget),
                timeout_s=eff_tmo, idle_timeout_s=self.cfg.idle_timeout_s,
                disallowed_tools=("WebFetch", "WebSearch") if self._seal_active else None, extra_env=stage_env,
            )
        self._record_stage(tag, res, role="builder", session_id=session_id, cumulative_session=(peer == "claude" and self._peer_runner is None and self._builder_runner is None))
        return res

    def _call_critic(
        self, tag: str, prompt: str, *, images: list[str] | None = None, timeout_s: int | None = None,
        budget: float = 4.0, home_suffix: str = "", cwd: Path | None = None,
    ) -> dict[str, Any]:
        lp = self.log_dir / f"{tag}.log"
        eff_tmo = self._clamp_stage_timeout(timeout_s, reserve_s=60, min_s=45)
        critic_idle = int(self.cfg.idle_timeout_s) if self.cfg.idle_timeout_s else None
        run_cwd = cwd if cwd is not None else self.app_dir
        critic_env = {
            "MA_ACQUIRE_CACHE": "off",
            "MA_ACQUIRE_CACHE_LOCKED": "1",
            "MA_ACQUIRE_CACHE_DIR": "",
            "MA_ACQUIRE_BLOB_ACCOUNT": "",
            "MA_ACQUIRE_BLOB_PREFIX": "",
            "_V3_RUN_PROC_TOKEN": self._run_proc_token,
            **({"V3_SEAL_ACTIVE": "1"} if self._seal_active else {}),
        }
        if self._critic_runner is not None:
            ckw: dict[str, Any] = {"tag": tag, "prompt": prompt, "images": images or [], "timeout_s": eff_tmo, "budget": budget}
            if accepts_kwarg(self._critic_runner, "extra_env"):
                ckw["extra_env"] = critic_env
            if cwd is not None and accepts_kwarg(self._critic_runner, "cwd"):
                ckw["cwd"] = run_cwd
            if "extra_env" in ckw:
                res = self._critic_runner(**ckw)
            else:
                with _scoped_run_proc_token_env(self._run_proc_token):
                    res = self._critic_runner(**ckw)
        elif self.cfg.critic == "codex":
            res = run_codex(
                prompt, model=self.cfg.critic_model, fallback_model=self.cfg.critic_fallback_model, cwd=run_cwd,
                codex_home=self.state_dir / f"codex_critic{home_suffix}", log_path=lp, resume=False, read_only=True,
                images=images, timeout_s=eff_tmo, idle_timeout_s=critic_idle, extra_env=critic_env,
            )
        else:
            res = run_claude(
                prompt, model=self.cfg.critic_model, cwd=run_cwd, cfg_dir=self.state_dir / f"claude_critic{home_suffix}",
                log_path=lp, resume=False, read_only=True, max_budget_usd=self._resolve_cli_budget(budget),
                timeout_s=eff_tmo, idle_timeout_s=critic_idle, extra_env=critic_env,
            )
        self._record_stage(tag, res, role="critic", session_id=f"critic_{tag}", cumulative_session=False)
        return res

    def _run_guarded_critic(
        self, tag: str, prompt: str, *, stage_label: str, images: list[str] | None = None,
        budget: float = 4.0, home_suffix: str = "", timeout_s: int | None = None,
    ) -> tuple[dict[str, Any], bool, dict[str, str]]:
        guard_snap = self.state_dir / "critic_guard_snapshot"
        self._save_snapshot(target_dir=guard_snap)
        before = self._hash_locked_files(include_publication=True)
        response = self._call_critic(tag, prompt, images=images, timeout_s=timeout_s, budget=budget, home_suffix=home_suffix)
        after = self._hash_locked_files(include_publication=True)
        if changed := [k for k in before.keys() | after.keys() if before.get(k) != after.get(k)]:
            response["read_only_mutations"] = sorted(set(response.get("read_only_mutations") or []) | set(changed))
        mutated = bool(self._handle_critic_mutations([(tag, response)], stage_label=stage_label, restore_from_snapshot=False))
        if mutated:
            self._restore_snapshot(source_dir=guard_snap, exact=True)
            after = self._hash_locked_files(include_publication=True)
        return response, mutated, after

    def _prepare_consortium_workspace(self, work_dir: Path) -> None:
        prepare_consortium_workspace(self.app_dir, work_dir)

    def _run_consortium_and_autopsy(self, instruction: str, *, is_deep: bool, budget_scale: float) -> tuple[Path, Path, dict[str, Any], dict[str, Any], int, bool]:
        return run_consortium_and_autopsy(self, instruction, is_deep=is_deep, budget_scale=budget_scale)

    def _run_verify(self, stage: str = "full") -> dict[str, Any]:
        if stage == "full" and self.cfg.enable_holdout_seal and not self._seal_active:
            self._seal_mgr.record_post_unlock_evaluation(label="verify_full")
        if self._verify_runner is not None:
            return self._verify_runner(app_dir=self.app_dir, stage=stage)
        eff_repro = int(self.cfg.repro_timeout_s)
        if (rem := self._remaining_run_s()) is not None:
            eff_repro = max(15, min(eff_repro, int(rem)))
        locked_dc = self._locked_contract_path()
        forb_roots: list[Path] = [self.state_dir]
        for extra_root in (self.cfg.local_data_dir, self.cfg.acquire_cache_dir, DEFAULT_CACHE_DIR):
            if extra_root is None:
                continue
            try:
                er_res = Path(extra_root).expanduser().resolve()
            except OSError:
                continue
            if er_res != self.app_dir and er_res not in forb_roots:
                forb_roots.append(er_res)
        host_sa: dict[str, Any] = {"configured": False, "seal_status": "not_configured"}
        if self.cfg.enable_holdout_seal:
            led = self._seal_mgr.load_ledger()
            if led.get("configured"):
                integ = self._seal_mgr.verify_frozen_integrity(led) if led.get("pre_holdout_freeze_digest") is not None else None
                host_sa = {
                    "configured": True,
                    "seal_status": led.get("seal_status"),
                    "frozen_integrity_ok": integ.get("ok") if isinstance(integ, dict) else None,
                    "pre_holdout_core_hashes": dict(led.get("pre_holdout_core_hashes") or {}),
                    "pre_holdout_state_hashes": dict(led.get("pre_holdout_state_hashes") or {}),
                    "pre_unlock_predictions_sha256": dict(led.get("pre_unlock_predictions_sha256") or {}),
                }
        return verifier.verify_workspace(
            self.app_dir, stage=stage, run_repro=(stage == "full"), repro_timeout_s=eff_repro,
            extra_pythonpath=self.cfg.extra_pythonpath, sealed_preholdout=self._seal_active,
            forbidden_roots=forb_roots, locked_contract_path=locked_dc if locked_dc.is_file() else None,
            locked_intervention_contract_path=self._active_locked_ic_path(),
            locked_intervention_contract_absent=bool(self._ic_intake_resolved and not self._ic_lock_active),
            is_deep=(self.cfg.mode == "deep"), evidence_cutoff_year=self._evidence_cutoff_year,
            repro_cache_dir=(self.state_dir / "repro_cache") if stage == "full" else None,
            host_seal_audit=host_sa,
        )

    def _extract_fork_invariance(self, verification: dict[str, Any] | None, claims: dict[str, str]) -> dict[str, Any]:
        """Extract fork_invariance / decision_flips from calibration/sensitivity artifacts and verifier metrics."""
        merged: dict[str, Any] = {}

        def _put_entry(key: str, val: dict[str, Any]) -> None:
            prev = merged.get(key)
            if isinstance(prev, dict) and (prev.get("flipped") or prev.get("decision_flipped")):
                merged[key] = {**val, "flipped": True, "invariant": False, "direction_invariant": False}
            else:
                merged[key] = {**(prev if isinstance(prev, dict) else {}), **val}

        def _ingest_fork(raw: Any) -> None:
            if not isinstance(raw, dict):
                return
            for k, v in raw.items():
                ks = str(k)
                if ks in claim_review._FORK_STUDY_KEYS:
                    if isinstance(v, bool):
                        merged[ks] = bool(merged.get(ks)) if ks in ("flipped", "decision_flipped", "magnitude_sensitive") else (v if merged.get(ks) is not False else False)
                        if ks in ("flipped", "decision_flipped", "magnitude_sensitive") and v:
                            merged[ks] = True
                elif isinstance(v, bool):
                    _put_entry(ks, {"invariant": v, "direction_invariant": v, "flipped": not v})
                elif isinstance(v, dict):
                    _put_entry(ks, v)

        def _ingest_flips(raw: Any) -> None:
            if isinstance(raw, bool):
                if raw:
                    merged["decision_flipped"] = True
                elif "decision_flipped" not in merged:
                    merged["decision_flipped"] = False
            elif isinstance(raw, (int, float)) and not isinstance(raw, bool):
                if raw > 0:
                    merged["decision_flipped"] = True
            elif isinstance(raw, list) and raw:
                # Sensitivity flip registers list stress-test conditions; only map items explicitly tagged to a valid claim_id
                # so documenting sensitivity thresholds never blanket-withholds unrelated or empirical claims.
                for it in raw:
                    cid = it.strip() if isinstance(it, str) else (str(it.get("claim_id") or it.get("claim") or "").strip() if isinstance(it, dict) else "")
                    if cid and cid in claims:
                        _put_entry(cid, {"flipped": True, "invariant": False, "direction_invariant": False})
            elif isinstance(raw, dict):
                if any(raw.get(sk) is True for sk in ("flipped", "decision_flipped", "any_flip", "has_flip")) or (
                    isinstance(raw.get("n_flips"), (int, float)) and not isinstance(raw.get("n_flips"), bool) and raw["n_flips"] > 0
                ):
                    merged["decision_flipped"] = True
                for k, v in raw.items():
                    ks = str(k)
                    if ks in ("flipped", "decision_flipped", "any_flip", "has_flip", "n_flips", "count"):
                        continue
                    if isinstance(v, bool):
                        _put_entry(ks, {"flipped": v, "invariant": not v, "direction_invariant": not v})
                    elif isinstance(v, (int, float)):
                        fl = v > 0
                        _put_entry(ks, {"flipped": fl, "invariant": not fl, "direction_invariant": not fl})
                    elif isinstance(v, dict):
                        ent = dict(v)
                        if (isinstance(ent.get("n_flips"), (int, float)) and ent["n_flips"] > 0) or (isinstance(ent.get("flips"), list) and ent["flips"]):
                            ent["flipped"] = True
                        _put_entry(ks, ent)
                    elif isinstance(v, list) and v:
                        _put_entry(ks, {"flipped": True, "invariant": False, "direction_invariant": False})

        for fn in ("calibration.json", "sensitivity.json"):
            p = self.app_dir / "output" / fn
            if p.is_file() and not p.is_symlink():
                try:
                    doc = json.loads(p.read_text(encoding="utf-8", errors="replace"))
                except Exception:
                    doc = None
                if isinstance(doc, dict):
                    _ingest_fork(doc.get("fork_invariance"))
                    _ingest_flips(doc.get("decision_flips"))
                    if isinstance(se := doc.get("structural_ensemble"), dict):
                        _ingest_fork(se.get("fork_invariance"))
                        _ingest_flips(se.get("decision_flips"))
        if isinstance(verification, dict) and isinstance(met := verification.get("metrics"), dict):
            _ingest_fork(met.get("fork_invariance"))
            _ingest_flips(met.get("decision_flips"))
        return merged

    def _recheck_findings(
        self, tag: str, phase: str, claims: dict[str, str], findings: list[dict[str, Any]],
        verification: dict[str, Any], *, stage: str, post_repair_round: bool = False,
        post_sync_fix: bool = False,
        prior_soft_caveats: list[str] | tuple[str, ...] | None = None,
        pre_verified_evidence_limited: list[dict[str, Any]] | None = None,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        recheck: dict[str, Any] = {"verdict": "SKIPPED"}
        checked_files: dict[str, str] = {}
        remaining = self._remaining_run_s()
        ready = stage == "cal" or self._can_publish_with_caveats(verification) or post_sync_fix
        min_rem = 60 if post_sync_fix else 120
        merged = claim_review.deduplicate_findings(list(findings))
        seen = {f.get("review_id") for f in merged if isinstance(f, dict)}
        for pf in claim_review.pivotal_target_findings(verification):
            if pf["review_id"] not in seen:
                merged.append(pf)
                seen.add(pf["review_id"])
        claim_meta = self._active_claim_metadata()
        if merged and ready and (remaining is None or remaining > min_rem):
            # v4.8.3 (#574): Prioritize pivotal open findings first and batch large (>35 item) rechecks into
            # <=30-item chunks so a single critic context window never degrades or times out on 80-114 findings.
            _imp_ord = {"pivotal_direction": 0, "pivotal": 1, "pivotal_magnitude": 2, "unspecified": 3, "non_pivotal": 4}
            merged.sort(key=lambda f: (
                0 if str(f.get("review_id") or "").startswith("pivotal_target:") else (1 if str(f.get("review_id") or "").startswith("pre_policy") else 2),
                _imp_ord.get(str(f.get("decision_impact") or "unspecified").strip().lower(), 3),
                str(f.get("review_id") or ""),
            ))
            chunk_sz = 30
            chunks = [merged] if len(merged) <= 35 else [merged[i : i + chunk_sz] for i in range(0, len(merged), chunk_sz)]
            all_assessments: list[dict[str, Any]] = []
            all_new_issues: list[dict[str, Any]] = []
            chunk_verdicts: list[str] = []
            chunk_summaries: list[str] = []
            mutated_any = False
            for c_idx, chunk in enumerate(chunks):
                if c_idx > 0:
                    rem_c = self._remaining_run_s()
                    if rem_c is not None and rem_c <= min_rem:
                        break
                c_tag = tag if len(chunks) == 1 else f"{tag}_b{c_idx + 1}"
                chunk_allowed_ids = {
                    str(fid).strip()
                    for f in chunk
                    for fid in (f.get("review_id"), *(f.get("merged_from_ids") or ()))
                    if isinstance(fid, str) and fid.strip()
                }
                resp, mutated, after = self._run_guarded_critic(
                    c_tag,
                    claim_review.recheck_prompt(
                        claims, chunk, phase,
                        verification=verification if (stage == "cal" or claim_review.pivotal_target_findings(verification)) else None,
                        claim_meta=claim_meta, post_repair_round=(post_repair_round or post_sync_fix),
                    ),
                    stage_label=c_tag, images=self._find_output_pngs(cal_only=stage == "cal")[:4],
                    budget=2.0, home_suffix=f"_{c_tag}",
                )
                if mutated:
                    mutated_any = True
                    verification = self._run_verify(stage=stage)
                    recheck = {"verdict": "ERROR", "summary": "The reviewer modified protected artifacts."}
                    checked_files = {}
                    break
                parsed_c = _parse_critic_verdict(resp, c_tag)
                checked_files.update(after)
                chunk_verdicts.append(str(parsed_c.get("verdict") or "ERROR").upper())
                if isinstance(parsed_c.get("summary"), str) and parsed_c["summary"].strip():
                    chunk_summaries.append(parsed_c["summary"].strip())
                if isinstance(parsed_c.get("assessments"), list):
                    all_assessments.extend(
                        a for a in parsed_c["assessments"]
                        if isinstance(a, dict) and str(a.get("review_id") or "").strip() in chunk_allowed_ids
                    )
                if isinstance(parsed_c.get("critical_issues"), list):
                    all_new_issues.extend(it for it in parsed_c["critical_issues"] if isinstance(it, dict))
            if not mutated_any and chunk_verdicts:
                if len(chunks) == 1:
                    recheck = {**parsed_c, "assessments": all_assessments}
                else:
                    comb_v = "ERROR" if any(v == "ERROR" for v in chunk_verdicts) else ("REVISE" if any(v == "REVISE" for v in chunk_verdicts) else "PASS")
                    recheck = {
                        "verdict": comb_v,
                        "summary": " | ".join(chunk_summaries)[:800],
                        "assessments": all_assessments,
                        "critical_issues": all_new_issues,
                    }
        det_ok, _, cur_soft_cavs = self._deterministic_cal_ok(
            verification, claims, stage2a_advisory_only=self._stage2a_status_advisory_only(verification),
        )
        det_eff_ok = det_ok if stage == "cal" else bool(verification.get("ok") or self._can_publish_with_caveats(verification))
        soft_cavs = list(dict.fromkeys([*(prior_soft_caveats or ()), *cur_soft_cavs]))
        fork_inv = self._extract_fork_invariance(verification, claims)
        assessed = claim_review.assess_claims(
            claims, merged, recheck, source=tag, artifact_hashes=checked_files, verification=verification,
            claim_meta=claim_meta, fork_invariance=fork_inv or None,
            deterministic_calibration_ok=det_eff_ok,
            soft_caveats=soft_cavs or None,
            pre_verified_evidence_limited=pre_verified_evidence_limited,
        )
        recheck_v = str(recheck.get("verdict") or "").upper()
        if post_sync_fix and recheck_v in ("PASS", "REVISE"):
            assessed["post_sync_reconciled"] = True
            assessed["post_sync_all_resolved"] = bool(not assessed.get("has_unresolved_findings") and verification.get("ok"))
        return assessed, verification

    def _checkpoint_identity(self, name: str, instruction: str) -> dict[str, Any]:
        ledger = self._seal_mgr.load_ledger()
        return {
            "schema": 2, "version": __version__, "name": name,
            "instruction_sha256": hashlib.sha256(instruction.encode()).hexdigest(),
            "app_dir": str(self.app_dir), "mode": self.cfg.mode, "builder_provider": self.cfg.builder,
            "holdout_seal_enabled": self.cfg.enable_holdout_seal, "holdout_configured": bool(ledger.get("configured")),
            "vault_files": hash_tree_recursive(self._seal_mgr.vault_dir),
            "stripped_files": hash_tree_recursive(self._seal_mgr.stripped_cache_dir),
            "intervention_contract_lock_sha256": self._ic_lock_sha256(),
        }

    def _checkpoint(self, name: str, context: _RunContext, calibration: _CalibrationState) -> None:
        if self._ephemeral_state:
            return
        self._save_snapshot(self.state_dir / "checkpoints" / name, checkpoint={
            **self._checkpoint_identity(name, context.instruction), "calibration": asdict(calibration),
            "stages": self.stages, "critic_mutations": self._critic_mutations,
            "repair_progress": self._repair_progress_log, "g1_repair_status": self._g1_repair_status,
            "stage125_data_gate": self._stage125_summary,
        })
        self._last_checkpoint = name
        self._flush_partial_meta()

    def _resume(self, context: _RunContext, name: str) -> dict[str, Any]:
        snap = self.state_dir / "checkpoints" / name
        if not snap.is_dir():
            snap = snap.with_name(snap.name + ".old")
        record = json.loads((snap / "checkpoint.json").read_text(encoding="utf-8"))
        ledger = self._seal_mgr.load_ledger()
        cur_ident = self._checkpoint_identity(name, context.instruction)
        if diffs := [
            k for k, v in cur_ident.items()
            if record.get(k, "" if k == "intervention_contract_lock_sha256" else None) != v
        ]:
            raise ValueError(f"Checkpoint provenance mismatch: {', '.join(diffs)}")
        expected_ic_sha = str(record.get("intervention_contract_lock_sha256") or "")
        if self.cfg.intervention_contract is not None:
            raw_ic = Path(self.cfg.intervention_contract).expanduser()
            self._reject_symlink_ancestors(raw_ic, "intervention_contract")
            if not raw_ic.is_file():
                raise FileNotFoundError(f"intervention_contract not found: {raw_ic}")
            supplied_sha = hashlib.sha256(raw_ic.read_bytes()).hexdigest()
            if supplied_sha != expected_ic_sha:
                raise ValueError("Checkpoint provenance mismatch: supplied intervention_contract differs from checkpoint lock")
        self._ic_lock_active = bool(expected_ic_sha)
        self._ic_intake_resolved = True
        if name == "calibration_review" and ledger.get("ever_unlocked"):
            raise ValueError("Calibration review cannot be resumed after holdout unlock")
        if record.get("files") != self._hash_locked_files(snap, include_publication=True):
            raise ValueError("Checkpoint artifact hashes do not match")
        self._prior_attempt_stages, self._prior_attempt_cost_usd = [], 0.0
        for meta_cand in (self.log_dir / "v3_run_meta.json", self.app_dir / "v3_run_meta.json"):
            if meta_cand.is_file() and not meta_cand.is_symlink():
                try:
                    prev_meta = json.loads(meta_cand.read_text(encoding="utf-8"))
                    if isinstance(prev_meta, dict):
                        if isinstance(prev_meta.get("prior_attempt_stages"), list):
                            self._prior_attempt_stages.extend(prev_meta["prior_attempt_stages"])
                        prev_st, ckpt_len = prev_meta.get("stages"), len(record.get("stages") or [])
                        if isinstance(prev_st, list) and len(prev_st) > ckpt_len:
                            self._prior_attempt_stages.extend(prev_st[ckpt_len:])
                        if self._prior_attempt_stages:
                            self._prior_attempt_cost_usd = compute_exact_total_cost(self._prior_attempt_stages, self.cfg.builder)[2]
                        elif isinstance(prev_meta.get("prior_attempt_cost_usd"), (int, float)):
                            self._prior_attempt_cost_usd = float(prev_meta["prior_attempt_cost_usd"])
                        break
                except Exception:
                    pass
        calibration = _CalibrationState(**record["calibration"])
        calibration.session = f"builder_checkpoint_{name}_{time.time_ns()}"
        self._restore_snapshot(snap, exact=True)
        self._seal_active = bool(ledger.get("currently_sealed"))
        self.stages, self._critic_mutations = record["stages"], record["critic_mutations"]
        self._repair_progress_log, self._g1_repair_status = record["repair_progress"], record["g1_repair_status"]
        self._stage125_summary = dict(record.get("stage125_data_gate") or {})
        self._last_checkpoint = name
        self._flush_partial_meta()
        if name == "calibration_review":
            ic_hard: list[str] = []
            verifier.check_intervention_contract(
                self.app_dir, ic_hard, [], {},
                locked_intervention_contract_path=self._active_locked_ic_path(),
            )
            if ic_hard:
                raise ValueError("Checkpoint intervention_contract verification failed: " + "; ".join(ic_hard))
            return self._review_calibration(context, calibration, fresh_session=True)
        pre_unlock_sealed = bool(
            ledger.get("currently_sealed")
            or (ledger.get("configured") and ledger.get("ever_unlocked") and ledger.get("pre_unlock_seal_status") in ("sealed", "partially_sealed"))
        )
        prev_seal = self._seal_active
        self._seal_active = pre_unlock_sealed
        try:
            calibration.verification = self._run_verify(stage="cal")
        finally:
            self._seal_active = prev_seal
        return self._run_policy(context, calibration, fresh_session=True)

    def _snapshot_cal_inputs(self) -> tuple[dict[str, str], str]:
        cal_p, cal_hash = self.app_dir / "output" / "calibration.json", ""
        if cal_p.is_file() and not cal_p.is_symlink():
            try:
                cal_hash = hashlib.sha256(cal_p.read_bytes()).hexdigest()
            except OSError:
                pass
        return hash_tree_recursive(self.app_dir / "model"), cal_hash

    def _resume_if_background_interrupted(
        self, stage_name: str, builder_res: dict[str, Any], pre_model: dict[str, str], pre_cal: str,
        *, session_id: str, budget: float,
    ) -> dict[str, Any]:
        if builder_res.get("timed_out"):
            return builder_res
        post_model, post_cal = self._snapshot_cal_inputs()
        cal_unchanged, model_changed = bool(pre_cal and post_cal == pre_cal), post_model != pre_model
        rc_nz = int(builder_res.get("rc") or 0) != 0 and int(builder_res.get("turns") or 0) > 0
        bg_phrase = any(tok in str(builder_res.get("final_text") or "").lower() for tok in _BG_WAIT_PHRASES)
        rem = self._remaining_run_s()
        if cal_unchanged and (rc_nz or (model_changed and bg_phrase)) and (rem is None or rem >= 300):
            print(f"[v3] {stage_name}: builder exited (rc={builder_res.get('rc')}) with stale calibration.json; issuing foreground resume...", flush=True)
            return self._call_builder(
                f"{stage_name}_fg_resume",
                "HEADLESS MODE INTERRUPTION DETECTED: Your previous turn ended while background shell processes were still running, "
                "leaving `output/calibration.json` UNCHANGED from before your `model/` edits. Do NOT use `run_in_background` or `&`. "
                "Run the revised calibration script SYNCHRONOUSLY in the foreground right now and verify `output/calibration.json`, "
                "`output/calibration_fit.csv`, and calibration figures are freshly updated before finishing.",
                resume=True, budget=budget,
                timeout_s=self._cal_stage_timeout(max_share_of_run=0.14, downstream_reserve_share=0.28),
                session_id=session_id,
            )
        return builder_res

    @staticmethod
    def _checkpoint_prompt(context: _RunContext, verification: dict[str, Any], prompt: str) -> str:
        return (
            "Continue from the restored workspace. Use the files on disk as the current state. "
            f"The original commission and calibration verification are included below.\n\n{context.instruction}\n\n"
            f"Calibration verification:\n{json.dumps(verification, indent=2)}\n\n{prompt}"
        )

    def run(self, instruction: str) -> dict[str, Any]:
        """Run complete Stage 1 -> 2a -> 2a.5 -> 2b -> 3 -> 4a -> 4b -> 5 pipeline."""
        if self.cfg.resume_from and self.cfg.stop_after is not None:
            raise ValueError("Cannot combine --resume-from with --stop-after")
        if self.cfg.resume_from and (self._ephemeral_state or self.cfg.resume_from not in CHECKPOINTS):
            raise ValueError("Resume requires a persistent state directory and a known checkpoint")
        if self.cfg.stop_after is not None and self.cfg.stop_after not in STOP_AFTER_POINTS:
            raise ValueError(f"stop_after must be None or one of {STOP_AFTER_POINTS}, got {self.cfg.stop_after!r}")
        if self.cfg.stop_after is not None and self.cfg.enable_holdout_seal and self._ephemeral_state:
            raise ValueError("Sealed early stop (--stop-after) requires a persistent --state-dir so the holdout vault is preserved")
        if self.cfg.prepared_intake and (self._ephemeral_state or not self.cfg.enable_holdout_seal):
            raise ValueError("Prepared intake requires a persistent state directory and holdout sealing")
        if self.cfg.prepared_intake and self.cfg.local_data_dir is not None:
            raise ValueError("local_data_dir cannot be combined with prepared_intake")
        if self.cfg.acquire_cache_dir is not None:
            validate_cache_dir(
                self.cfg.acquire_cache_dir,
                forbidden_dirs=(self.app_dir, self.log_dir, self.state_dir),
            )
        self.state_dir.mkdir(parents=True, mode=0o700, exist_ok=True)
        if not self._ephemeral_state and any(
            self.state_dir == d or d in self.state_dir.parents or self.state_dir in d.parents
            for d in (self.app_dir, self.log_dir)
        ):
            raise ValueError("Persistent state must be outside the workspace and separate from collected logs")
        self.app_dir.mkdir(parents=True, exist_ok=True)
        with (self.state_dir / "v3_run.lock").open("a") as s_lock, (self.app_dir / ".v3_run.lock").open("a") as w_lock:
            try:
                for lk in (s_lock, w_lock):
                    fcntl.flock(lk, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise RuntimeError("The v3 state directory or workspace is already in use") from exc
            if not self.cfg.resume_from and ((self.state_dir / "checkpoints").exists() or self._seal_mgr.ledger_path.exists()):
                raise ValueError("Use a fresh state directory or explicitly resume an existing checkpoint")
            return self._run_locked(instruction)

    def _run_locked(self, instruction: str) -> dict[str, Any]:
        self.log_dir.mkdir(parents=True, exist_ok=True)
        for sub in ("data_collected", "model", "output"):
            p = self.app_dir / sub
            if p.is_symlink():
                raise ValueError(f"Workspace directory {sub} must not be a symlink")
            p.mkdir(parents=True, exist_ok=True)
        t_start = time.monotonic()
        is_deep = str(self.cfg.mode).lower() == "deep"
        comp_mode = str(self.cfg.compute_mode or "auto").strip().lower()
        if self.cfg.compute_cap_core_hours is not None:
            cap_v = self.cfg.compute_cap_core_hours
            if isinstance(cap_v, bool) or not (math.isfinite(float(cap_v)) and float(cap_v) > 0.0):
                raise ValueError(f"compute_cap_core_hours must be finite and > 0, got {cap_v!r}")
        stage_env = {**os.environ, "V3_COMPUTE_MODE": comp_mode}
        if self.cfg.compute_cap_core_hours is not None:
            stage_env["MA_COMPUTE_MAX_CORE_HOURS"] = str(self.cfg.compute_cap_core_hours)
        comp_st = compute_status(mode=comp_mode, environ=stage_env)
        if comp_mode in ("coiled", "dask") and not comp_st["cloud_available"]:
            raise RuntimeError(f"compute_mode='{comp_mode}' requested, but MA_COMPUTE_SCHEDULER is not configured.")
        self._stage_extra_env = {"V3_COMPUTE_MODE": comp_mode, **({"MA_COMPUTE_MAX_CORE_HOURS": str(self.cfg.compute_cap_core_hours)} if self.cfg.compute_cap_core_hours is not None else {})}
        self._run_t0 = t_start
        self._run_deadline_mono = t_start + float(self.cfg.run_deadline_s) if (self.cfg.run_deadline_s and float(self.cfg.run_deadline_s) > 0) else None
        self._final_meta_written = False
        self._critic_mutations, self._repair_progress_log, self.stages = [], [], []
        self._reset_builder_cost_window()
        self._publication_status, self._last_checkpoint, self._stage125_summary, self._acquire_cache_summary = "pending", None, {}, {}
        self._prior_attempt_stages, self._prior_attempt_cost_usd = [], 0.0
        self._evidence_cutoff_year = verifier.extract_evidence_cutoff_year(instruction)
        unhandled_exc = False
        try:
            ctx = _RunContext(instruction, t_start, is_deep, 1.6 if is_deep else 1.0, comp_st, CLOUD_BURST_ADDENDUM if comp_st["cloud_active"] else "")
            return self._resume(ctx, self.cfg.resume_from) if self.cfg.resume_from else self._run_stages(ctx)
        except BaseException:
            unhandled_exc = True
            raise
        finally:
            procs_quiesced = False
            try:
                reap_res = reap_tagged_processes_detailed((self._run_proc_token,), grace_s=2.0)
                procs_quiesced = bool(isinstance(reap_res, dict) and reap_res.get("quiesced") and not reap_res.get("surviving_pids"))
            except Exception:
                procs_quiesced = False
            if not self._final_meta_written and (not self.cfg.resume_from or self._last_checkpoint):
                self._flush_partial_meta(status="interrupted")
            self._stage_extra_env = {}
            if self._ephemeral_state and (self.state_dir.exists() or self.state_dir.is_symlink()):
                can_delete_state = True
                if self._seal_mgr.vault_dir.is_dir():
                    try:
                        led_fin = self._seal_mgr.load_ledger()
                        still_locked = bool(led_fin.get("currently_sealed") or not led_fin.get("ever_unlocked"))
                        if still_locked:
                            if unhandled_exc and procs_quiesced:
                                if not (self.app_dir / "data_collected").is_symlink():
                                    self._seal_mgr._sync_new_stage1_files_into_vault(
                                        self.app_dir / "data_collected",
                                        set(led_fin.get("stripped_files") or []),
                                        set(led_fin.get("quarantined_files") or []),
                                    )
                                from v3.holdout_seal import _atomic_swap_dir as _restore_swap_dir
                                _restore_swap_dir(self._seal_mgr.vault_dir, self.app_dir / "data_collected")
                            else:
                                can_delete_state = False
                                print(
                                    f"[v3] Preserving sealed vault at {self._seal_mgr.vault_dir} "
                                    f"(unhandled_exc={unhandled_exc}, procs_quiesced={procs_quiesced})",
                                    flush=True,
                                )
                    except Exception as exc:
                        can_delete_state = False
                        print(
                            f"[v3] WARNING: vault restore failed ({exc}); preserving ephemeral vault at {self._seal_mgr.vault_dir}",
                            flush=True,
                        )
                if can_delete_state:
                    _rmtree_safe(self.state_dir)

    def _run_stage125_data_gate(self, instruction: str, *, is_deep: bool, budget_scale: float, s1_session: str) -> dict[str, Any]:
        """Stage 1.25: Pre-seal deterministic intake + dry-run holdout-seal check + cross-family data-sufficiency audit."""
        def _det_intake() -> tuple[list[str], list[str], dict[str, Any], dict[str, Any]]:
            hard, warn, met = [], [], {}
            has_man, cp = (self.app_dir / "data_collected" / "manifest.json").is_file(), self.app_dir / "decision_contract.yaml"
            if self._verify_runner is None or has_man:
                verifier.check_data_and_contract(self.app_dir, hard, warn, met)
            elif cp.is_file() and not cp.is_symlink():
                try:
                    import yaml as _yaml
                    if isinstance(cdoc := _yaml.safe_load(cp.read_text(encoding="utf-8")), dict):
                        hard.extend(verifier._evidence_contract_issues(cdoc))
                        hard.extend(verifier._pivotal_targets_contract_issues(cdoc))
                except Exception as exc:
                    hard.append(f"decision_contract.yaml parse error: {exc}")
            verifier.check_intervention_contract(
                self.app_dir, hard, warn, met,
                locked_intervention_contract_path=self._active_locked_ic_path(),
            )
            seal_dry = self._seal_mgr.dry_run_seal_check() if self.cfg.enable_holdout_seal else {"configured": False, "predicted_seal_status": "disabled", "ok": True}
            return hard, warn, met, seal_dry

        intake_hard, intake_warn, intake_met, seal_dry = _det_intake()
        crit_obj: dict[str, Any] = {"verdict": "SKIPPED", "critical_issues": []}
        if (rem := self._remaining_run_s()) is None or rem > 300:
            crit_res, mut, _ = self._run_guarded_critic(
                "stage125_data_sufficiency_critic",
                STAGE125_DATA_CRITIC_PROMPT.format(instruction=instruction, intake_json=json.dumps({
                    "contract_and_data_hard_failures": intake_hard, "contract_and_data_warnings": intake_warn[:12],
                    "metrics": intake_met, "seal_dry_run": seal_dry,
                }, indent=2)),
                stage_label="stage125", budget=1.5, home_suffix="_s125_data",
            )
            crit_obj = {"verdict": "ERROR", "summary": "Stage 1.25 critic mutated protected Stage-1 artifacts.", "critical_issues": []} if mut else _parse_critic_verdict(crit_res, "Stage 1.25 data sufficiency")
        blocking_issues = [
            it for it in (crit_obj.get("critical_issues") or [])
            if isinstance(it, dict) and str(it.get("severity") or "HIGH").strip().upper() in ("BLOCKING", "HIGH")
        ]
        needs_topup = bool(intake_hard or not seal_dry.get("ok", True) or (str(crit_obj.get("verdict") or "").upper() == "REVISE" and blocking_issues))
        topup_ran = False
        if needs_topup and ((rem_t := self._remaining_run_s()) is None or rem_t > 360):
            topup_ran = True
            self._call_builder(
                "stage125_data_topup",
                "Read existing workspace files (`decision_contract.yaml`, `data_collected/manifest.json`, `data_collected/data_forensics.md`) on disk and execute this targeted top-up cleanly.\n\n"
                + STAGE125_TOPUP_PROMPT.format(gate_json=json.dumps({
                    "contract_and_data_hard_failures": intake_hard, "seal_dry_run": seal_dry,
                    "critic_summary": crit_obj.get("summary") or "", "critical_issues": blocking_issues,
                }, indent=2)),
                resume=False, budget=self._builder_cap(9.0, budget_scale, min_headroom=3.5),
                session_id=f"{s1_session}_topup", effort="medium", disallowed_tools=("Agent",),
            )
            intake_hard, intake_warn, intake_met, seal_dry = _det_intake()
        summary = {"critic_verdict": crit_obj.get("verdict"), "n_high_issues": len(blocking_issues), "topup_ran": topup_ran, "post_gate_hard_failures": intake_hard, "post_gate_seal_dry_run": seal_dry}
        try:
            (self.log_dir / "stage125_data_gate.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        except OSError:
            pass
        return summary

    def _evaluate_ratchet_step(
        self, loop_name: str, step_i: int, best_score: dict[str, Any], best_snap: Path,
        rep: dict[str, Any], res: dict[str, Any], verify_stage: str, *, record_trace: bool = False,
        pre_seal_digests: list[str] | None = None,
    ) -> tuple[bool, dict[str, Any], dict[str, Any], str]:
        """Evaluate one Stage-2a/Stage-3 repair pass against diminishing-returns & rollback ratchet."""
        curr = self._score_workspace_state(rep)
        if rep.get("ok"):
            self._save_snapshot(target_dir=best_snap)
            self._repair_progress_log.append({"loop": loop_name, "iter": step_i, "action": "stop_done", "reason": "verified_ok", "score": curr})
            return True, curr, rep, "verified_ok"
        if res.get("timed_out"):
            self._repair_progress_log.append({"loop": loop_name, "iter": step_i, "action": "continue_handoff", "reason": res.get("timeout_reason") or "timed_out", "score": curr})
            return False, best_score, rep, "max_repairs_after_timeout"
        action, reason = evaluate_repair_progress(best_score, curr, rel_tol=self.cfg.diminishing_returns_rel_tol)
        self._repair_progress_log.append({"loop": loop_name, "iter": step_i, "action": action, "reason": reason, "score": curr})
        if record_trace:
            self._record_decision(loop_name, action, reason=reason, inputs={"iter": step_i, "prev_best": best_score}, candidate={"curr_score": curr, "hard_failures": list(rep.get("hard_failures") or [])[:5]})
        if action == "continue_improved":
            self._save_snapshot(target_dir=best_snap)
            return False, curr, rep, "max_repairs_reached"
        if action == "rollback_stop":
            self._restore_snapshot(source_dir=best_snap)
            if verify_stage == "full" and self.cfg.enable_holdout_seal and pre_seal_digests:
                self._seal_mgr.reconcile_rolled_back_metadata_attempt(pre_seal_digests)
            return True, best_score, self._run_verify(stage=verify_stage), f"regressed_rolled_back:{reason}"
        return True, best_score, rep, f"diminishing_returns:{reason}"

    def _run_stages(self, context: _RunContext) -> dict[str, Any]:
        instruction, is_deep, budget_scale = context.instruction, context.is_deep, context.budget_scale
        self._reset_builder_cost_window()
        use_consortium = bool(self.cfg.consortium_boxloop) if self.cfg.consortium_boxloop is not None else (is_deep or self.cfg.stop_after == "consortium")
        s1_session = "builder_s1" if use_consortium else "builder_main"
        s2_session = "builder_s2" if use_consortium else "builder_main"

        if self.cfg.pre_access_holdout_seal is not None and not self.cfg.enable_holdout_seal:
            raise ValueError("pre_access_holdout_seal cannot be used when enable_holdout_seal is False")
        if self.cfg.prepared_intake:
            if self.cfg.pre_access_holdout_seal is not None:
                raise ValueError("pre_access_holdout_seal cannot be combined with prepared_intake")
            if self.cfg.local_data_dir is not None:
                raise ValueError("local_data_dir cannot be combined with prepared_intake")
            if any(any((self.app_dir / sub).iterdir()) for sub in ("model", "output")):
                raise ValueError("Prepared intake requires empty model and output directories")
            hard: list[str] = []
            self._stage_and_lock_intervention_contract()
            verifier.check_data_and_contract(self.app_dir, hard, [], {})
            verifier.check_intervention_contract(
                self.app_dir, hard, [], {},
                locked_intervention_contract_path=self._active_locked_ic_path(),
            )
            if hard:
                raise ValueError("Prepared intake validation failed: " + "; ".join(hard))
        else:
            s1_local_note = ""
            validated_local: Path | None = None
            ingested_local: list[dict[str, Any]] | None = None
            deferred_blinded_note = ""
            pre_led: dict[str, Any] | None = None
            pre_seal_cfg: dict[str, Any] | None = None
            if self.cfg.local_data_dir is not None:
                raw_local = Path(self.cfg.local_data_dir).expanduser()
                validated_local = self._validate_local_data_dir(raw_local, app_dir=self.app_dir)
            if self.cfg.enable_holdout_seal:
                pre_seal_cfg = self._load_pre_access_seal_cfg(validated_local)
            if validated_local is not None:
                raw_local = Path(self.cfg.local_data_dir).expanduser()  # type: ignore[arg-type]
                has_explicit_exclusions = bool(
                    (self.cfg.local_data_exclude_regex and str(self.cfg.local_data_exclude_regex).strip())
                    or self.cfg.local_data_exclude_ids
                )
                if has_explicit_exclusions:
                    from v3.lib.acquire import EvidenceStore
                    ingested_local = EvidenceStore(
                        self.app_dir / "data_collected",
                        exclude_title_regex=self.cfg.local_data_exclude_regex,
                        exclude_ids=self.cfg.local_data_exclude_ids,
                    ).ingest_local_data(raw_local)
                elif pre_seal_cfg is not None:
                    # Explicit host pre-access holdout seal governs blinding of staged local_data BEFORE Stage 1.
                    from v3.lib.acquire import EvidenceStore
                    ingested_local = EvidenceStore(self.app_dir / "data_collected").ingest_local_data(raw_local)
                elif _BLINDING_CLAUSE_RE.search(instruction):
                    deferred_blinded_note = (
                        f"\n\n## Local Data Directory Pending Blinded Ingestion\n"
                        f"A local data directory was provided at `{validated_local}`, but the commission contains "
                        f"blinding/exclusion constraints and no explicit pre-Stage-1 exclusion policy was supplied. "
                        f"Unblinded pre-Stage-1 auto-ingest was intentionally deferred. During Stage 1, ingest "
                        f"approved files from `{validated_local}` ONLY via a blinded "
                        f"`EvidenceStore(data_dir, exclude_title_regex=..., exclude_ids=...).ingest_local_data({str(validated_local)!r})` "
                        f"configured with the commission's exclusion rules.\n"
                    )
                else:
                    from v3.lib.acquire import EvidenceStore
                    ingested_local = EvidenceStore(self.app_dir / "data_collected").ingest_local_data(raw_local)
            if self.cfg.enable_holdout_seal and pre_seal_cfg is not None:
                if deferred_blinded_note:
                    raise ValueError("pre_access_holdout_seal cannot be used when local_data_dir ingestion is deferred due to missing blinding exclusions")
                pre_led = self._seal_mgr.seal_from_contract(before_agent_access=True, seal_cfg_override=pre_seal_cfg)
                last_ev = (pre_led.get("events") or [{}])[-1] if isinstance(pre_led.get("events"), list) else {}
                deferred_empty_ok = (
                    isinstance(last_ev, dict)
                    and last_ev.get("action") == "pre_access_deferred_empty_data"
                    and not (pre_led.get("unsealed_files") or [])
                )
                pre_failed = (
                    (not pre_led.get("pre_access_seal_cfg"))
                    or (not deferred_empty_ok and pre_led.get("seal_status") not in ("sealed", "literature_only"))
                )
                if pre_failed:
                    # Restore pre-existing raw data from vault before raising so ephemeral state cleanup never deletes user files
                    if self._seal_mgr.vault_dir.is_dir():
                        from v3.holdout_seal import _atomic_swap_dir as _restore_swap_dir
                        _restore_swap_dir(self._seal_mgr.vault_dir, self.app_dir / "data_collected")
                    if not pre_led.get("pre_access_seal_cfg"):
                        raise ValueError(f"Host pre-access holdout seal failed to persist pre_access_seal_cfg (status={pre_led.get('seal_status')!r})")
                    raise ValueError(f"Host pre-access holdout seal failed on local data (status={pre_led.get('seal_status')!r}, unsealed={pre_led.get('unsealed_files')})")
                if pre_led.get("currently_sealed"):
                    self._export_host_seal_ledger(pre_led)
            if ingested_local is not None:
                quar = {str(q).removeprefix("./").removeprefix("data_collected/") for q in ((pre_led or {}).get("quarantined_files") or [])}
                visible_ingested = [
                    it for it in ingested_local
                    if (fn_n := str(it.get("filename") or "").removeprefix("./").removeprefix("data_collected/")) not in quar
                    and (not quar or (self.app_dir / "data_collected" / fn_n).is_file())
                ]
                s1_local_note = self._format_local_inputs_inventory(visible_ingested)
            elif deferred_blinded_note:
                s1_local_note = deferred_blinded_note
            if pre_led and pre_led.get("currently_sealed"):
                s1_local_note += (
                    "\n\n## Host Pre-Access Holdout Seal Active\n"
                    f"The host already stripped `{pre_led.get('n_rows_stripped', 0)}` holdout row(s) and quarantined "
                    f"`{len(pre_led.get('quarantined_files') or [])}` file(s) from `data_collected/` BEFORE Stage 1 began "
                    f"(`sealed_before_agent_access={bool(pre_led.get('sealed_before_agent_access'))}`). "
                    "Keep these rules aligned in `decision_contract.yaml['holdout_seal']`.\n"
                )
            self._stage_and_lock_intervention_contract(
                validated_local=None if deferred_blinded_note else validated_local,
                pre_seal_cfg=pre_seal_cfg,
            )
            # Destroy ephemeral Coiled `.dmb_payload/local_data` staging copy once raw holdout data is vaulted,
            # preventing Stage-1 agents from reading unsealed source CSVs outside `app/data_collected/`.
            if (
                pre_led
                and pre_led.get("currently_sealed")
                and validated_local is not None
                and validated_local.name == "local_data"
                and validated_local.parent.name == ".dmb_payload"
            ):
                _rmtree_safe(validated_local)
            ic_note = self._format_intervention_contract_note()
            s1_prompt = (
                STAGE1_PROMPT.format(instruction=instruction, app_dir=str(self.app_dir))
                + (DEEP_STAGE1_ADDENDUM if is_deep else "")
                + s1_local_note
                + ic_note
            )
            self._call_builder("stage1_acquire_eda", s1_prompt, resume=False, budget=self._builder_cap(6.0, budget_scale, min_headroom=4.0), session_id=s1_session, effort="medium")
            if self.cfg.enable_stage125_gate:
                self._stage125_summary = self._run_stage125_data_gate(instruction, is_deep=is_deep, budget_scale=budget_scale, s1_session=s1_session)
            self._acquire_cache_summary = self._summarize_acquire_cache_telemetry()
            if self._acquire_cache_summary.get("http_calls") or self._acquire_cache_summary.get("manifest_files"):
                ac = self._acquire_cache_summary
                pfx_lbl = f"{ac['blob_account']}/{ac['blob_prefix']}" if ac.get("blob_account") and ac.get("blob_prefix") else (ac.get("blob_prefix") or "local-only")
                warn_bit = f" blob_errors={ac['blob_errors']}" if ac.get("blob_errors") else ""
                print(
                    f"[v3] Stage-1 acquire cache: mode={ac['mode']} l2={pfx_lbl} | "
                    f"http={ac['http_calls']} (l1_hits={ac['l1_hits']}, l2_blob_hits={ac['l2_blob_hits']}, "
                    f"live={ac['live_calls']}, wayback={ac['wayback_calls']}{warn_bit}) | "
                    f"manifest_files={ac['manifest_files']} (raw_http={ac['manifest_raw_http']}, "
                    f"from_cache={ac['manifest_from_cache']}, l2_blob={ac['manifest_l2_blob']})",
                    flush=True,
                )

        self._lock_intake_contract()
        primary_claims = claim_review.read_primary_claims(self.app_dir / "decision_contract.yaml")
        self._seal_active, self._g1_repair_status, self._publication_status = False, "not_needed", "pending"
        if self.cfg.enable_holdout_seal:
            seal_led = self._seal_mgr.seal_from_contract(before_agent_access=self.cfg.prepared_intake)
            last_seal_ev = (seal_led.get("events") or [{}])[-1] if isinstance(seal_led.get("events"), list) else {}
            if isinstance(last_seal_ev, dict) and last_seal_ev.get("action") == "seal_rejected_symlink":
                raise ValueError(f"Holdout seal rejected symlinks in data_collected/: {seal_led.get('unsealed_files')}")
            ic_phase_now = ""
            if (ic_ws_p := self.app_dir / "intervention_contract.yaml").is_file() and not ic_ws_p.is_symlink():
                try:
                    ic_d = verifier._load_yaml_strict_unique(ic_ws_p.read_text(encoding="utf-8"))
                    if isinstance(ic_d, dict):
                        ic_phase_now = str(ic_d.get("study_phase") or "").strip().lower()
                except Exception:
                    ic_phase_now = ""
            if self.cfg.prepared_intake and seal_led.get("seal_status") != "sealed":
                if not (ic_phase_now == "phase2_unblinded_recalibration" and seal_led.get("seal_status") in (None, "", "not_configured")):
                    raise ValueError(f"Prepared intake requires a complete holdout seal, got {seal_led.get('seal_status')}")
            self._seal_active = bool(seal_led.get("currently_sealed"))
            self._export_host_seal_ledger(seal_led)
            if self._seal_active and not use_consortium:
                s2_session = "builder_s2_sealed"
                self._reset_builder_cost_window()

        if self.cfg.stop_after == "intake":
            self._record_decision("stop_after", "stop", reason="stopped_after_intake")
            meta = self._flush_partial_meta(
                status="stopped_after_intake", verify_ok=False,
                stage5_pub_brief_ok=False, stage5_pub_brief_bytes=0,
            )
            self._final_meta_written = True
            return meta

        phys_crit_obj: dict[str, Any] = {"verdict": "SKIPPED"}
        consortium_bakeoff, autopsy_bytes, consortium_b_fallback_used = None, 0, False
        upfront_lab_summary: dict[str, Any] = {
            "triggered": False, "status": "skipped", "stop_reason": "consortium_disabled",
            "waves_executed": 0, "n_probes_run": 0, "winning_probe_id": None,
            "winning_work_dir": None, "lab_unresolved_mechanisms": False,
        }
        s2a_core = (
            STAGE2A_PROMPT + (DEEP_STAGE2A_ADDENDUM if is_deep else "")
            + context.cloud_addendum + self._format_intervention_contract_note()
        )
        if use_consortium:
            work_a, work_b, phys_crit_obj, consortium_bakeoff, autopsy_bytes, consortium_b_fallback_used = self._run_consortium_and_autopsy(
                instruction, is_deep=is_deep, budget_scale=budget_scale,
            )
            upfront_lab_summary = dict((consortium_bakeoff or {}).get("upfront_lab") or upfront_lab_summary)
            if self.cfg.stop_after == "consortium":
                exec_failed = bool((consortium_bakeoff or {}).get("execution_failed"))
                stop_status = "consortium_execution_failed" if exec_failed else "stopped_after_consortium"
                self._record_decision(
                    "stop_after", "stop", reason=stop_status,
                    inputs={"upfront_lab": upfront_lab_summary, "execution_failed": exec_failed},
                )
                meta = self._flush_partial_meta(
                    status=stop_status,
                    consortium_enabled=use_consortium, consortium_b_fallback_used=consortium_b_fallback_used,
                    physics_critic_verdict=phys_crit_obj.get("verdict"), consortium_autopsy_bytes=autopsy_bytes,
                    consortium_bakeoff=consortium_bakeoff, upfront_lab=upfront_lab_summary,
                    verify_ok=False, stage5_pub_brief_ok=False, stage5_pub_brief_bytes=0,
                )
                self._final_meta_written = True
                return meta
            self._reset_builder_cost_window()
            lab_ctx_section = ""
            if upfront_lab_summary.get("status") == "ready" and upfront_lab_summary.get("winning_work_dir"):
                lab_ctx_section = (
                    "\n\n## Upfront Experimentation Lab Winning Probe\n"
                    f"Lab probe `{upfront_lab_summary.get('winning_probe_id')}` cleared all pre-holdout readiness gates. "
                    f"Read `model/lab_scoreboard.json`, `model/lab_winning_probe.json`, and inspect `{upfront_lab_summary.get('winning_work_dir')}/model/` "
                    "as the primary starting point for Model v2."
                )
            elif upfront_lab_summary.get("lab_unresolved_mechanisms"):
                lab_ctx_section = (
                    "\n\n## Upfront Experimentation Lab Negative-Result Ledger (`lab_unresolved_mechanisms = true`)\n"
                    f"The Upfront Lab completed {upfront_lab_summary.get('waves_executed', 0)} wave(s) without clearing all readiness gates "
                    f"(`{upfront_lab_summary.get('stop_reason', '')}`). Inspect `model/lab_scoreboard.json` and the negative-result ledger in "
                    "`model/mechanism_autopsy.md` — do NOT repeat already-falsified dead ends.\n"
                    "**MANDATORY FAST STRUCTURAL FEASIBILITY PRE-GATE (`<= 10 min`):** Before launching multi-hour full MCMC/SMC posterior sampling, "
                    "run a fast MAP / low-draw structural feasibility check against core pre-holdout free-run trajectories and `pivotal_targets`. "
                    "If the candidate structure still fails core free-run or pivotal-target readiness after cheap iteration, either pivot equations "
                    "immediately on fast runs OR emit a clean, reproducible honest abstention (`stage2a_status.ready_for_policy_runs = false`) early "
                    "rather than spending hours sampling a structurally failing skeleton."
                )
            s2a_prompt = STAGE2A_BOXLOOP_V2_PROMPT.format(
                app_dir=str(self.app_dir), instruction=instruction, work_a_dir=str(work_a), work_b_dir=str(work_b),
                lab_context_section=lab_ctx_section, stage2a_core_requirements=s2a_core,
            )
            s2a_resume = False
        else:
            if self.cfg.stop_after == "consortium":
                self._record_decision("stop_after", "stop", reason="stopped_after_consortium", inputs={"upfront_lab": upfront_lab_summary})
                meta = self._flush_partial_meta(
                    status="stopped_after_consortium",
                    consortium_enabled=False, consortium_b_fallback_used=False,
                    physics_critic_verdict="SKIPPED", consortium_autopsy_bytes=0,
                    consortium_bakeoff=None, upfront_lab=upfront_lab_summary,
                    verify_ok=False, stage5_pub_brief_ok=False, stage5_pub_brief_bytes=0,
                )
                self._final_meta_written = True
                return meta
            s2a_prompt, s2a_resume = s2a_core, not self._seal_active
            if self._seal_active:
                s2a_prompt = (
                    "[HOST PRE-HOLDOUT SEAL ACTIVE: Holdout rows/columns have been stripped from `data_collected/` for Stage 2a. "
                    "Fit and validate strictly on pre-holdout data. Holdout will be unlocked once at Stage 2b after your model is frozen.]\n\n" + s2a_prompt
                )
            if self.cfg.prepared_intake:
                s2a_prompt = instruction + "\n\n" + s2a_prompt

        s2a_res = self._call_builder(
            "stage2a_model_calibrate", s2a_prompt, resume=s2a_resume,
            budget=self._builder_cap(13.0, budget_scale, min_headroom=6.0),
            timeout_s=self._cal_stage_timeout(max_share_of_run=0.25, downstream_reserve_share=0.35),
            session_id=s2_session,
        )
        cal_rep = self._run_verify(stage="cal")
        prev_cal_timed_out = bool(s2a_res.get("timed_out"))
        cal_best_snap, cal_best_score = self.state_dir / "cal_best_snapshot", self._score_workspace_state(cal_rep)
        cal_stop_reason = "verified_ok" if cal_rep.get("ok") else "not_run"
        if not cal_rep.get("ok"):
            self._save_snapshot(target_dir=cal_best_snap)
        lab_waves_ran = int((upfront_lab_summary or {}).get("waves_executed") or 0)
        lab_unresolved = bool((upfront_lab_summary or {}).get("lab_unresolved_mechanisms"))
        eff_max_cal_repairs = min(int(self.cfg.max_cal_repairs), 2) if lab_waves_ran >= 1 else int(self.cfg.max_cal_repairs)
        for cal_i in range(1, max(0, eff_max_cal_repairs) + 1):
            if cal_rep.get("ok"):
                cal_stop_reason = "verified_ok"
                break
            cur_cal_codes = set(
                cal_rep["hard_codes"]
                if (isinstance(cal_rep.get("hard_codes"), list) and len(cal_rep["hard_codes"]) == len(cal_rep.get("hard_failures") or []))
                else [verifier.classify_hard_failure_code(h) for h in (cal_rep.get("hard_failures") or [])]
            )
            # v4.8.2: When EVERY deterministic host calibration gate passed and the ONLY remaining hard code
            # is standalone non-abstention STAGE2A_STATUS_NOT_READY (advisory memo ideal, e.g. fold ESS<1000
            # or secondary H1/H2 separation proxy), stop burning 2-4h in repair loops and proceed directly
            # to Stage 2a.5 visual/mechanistic review. Inspect ALL verdict containers (`stage2a_status`,
            # `stage2a_verdict`, `calibration_verdict`) and reject incomplete, failed, or explicit abstention states.
            if not prev_cal_timed_out and cur_cal_codes == {"STAGE2A_STATUS_NOT_READY"}:
                s2a_adv_only = self._stage2a_status_advisory_only(cal_rep)
                det_only_ok, _, _ = self._deterministic_cal_ok(cal_rep, primary_claims, stage2a_advisory_only=s2a_adv_only)
                if det_only_ok and s2a_adv_only is True:
                    cal_stop_reason = "stage2a_advisory_status_only"
                    self._repair_progress_log.append({
                        "loop": "stage2a_cal", "iter": cal_i,
                        "action": "stop_advisory_status_only", "reason": cal_stop_reason,
                        "score": cal_best_score,
                    })
                    self._record_decision(
                        "stage2a_cal", "stop_advisory_status_only", reason=cal_stop_reason,
                        inputs={"iter": cal_i, "hard_codes": sorted(cur_cal_codes)},
                        candidate={"score": cal_best_score},
                    )
                    break
            # When Upfront Lab already reported unresolved mechanisms and a completed (non-timed-out)
            # pass explicitly declared honest structural abstention (ready_for_policy_runs=false,
            # non-incomplete status, with only structural-fit/pivotal codes), stop after 1 bounded repair pass.
            _abst_ok_codes = {"STAGE2A_STATUS_NOT_READY", "PIVOTAL_TARGET_MISS", "FIT_TRAIN_WAPE", "FIT_POOLED_TRAIN_WAPE", "FIT_ROLLING_WAPE"}
            if lab_unresolved and cal_i >= 2 and not prev_cal_timed_out and "STAGE2A_STATUS_NOT_READY" in cur_cal_codes and cur_cal_codes <= _abst_ok_codes:
                explicit_abst = False
                cal_p_chk = self.app_dir / "output" / "calibration.json"
                if cal_p_chk.is_file() and not cal_p_chk.is_symlink():
                    try:
                        _cdoc = json.loads(cal_p_chk.read_text(encoding="utf-8", errors="replace"))
                        _s2s = _cdoc.get("stage2a_status") if isinstance(_cdoc, dict) else None
                        _st_lbl = str((_s2s or {}).get("status") or "").strip().lower() if isinstance(_s2s, dict) else ""
                        explicit_abst = bool(
                            isinstance(_s2s, dict)
                            and _s2s.get("ready_for_policy_runs") is False
                            and _st_lbl not in ("incomplete", "timed_out", "timeout", "error", "unconverged", "running", "in_progress")
                        )
                    except Exception:
                        explicit_abst = False
                if explicit_abst:
                    cal_stop_reason = "honest_structural_abstention"
                    self._repair_progress_log.append({
                        "loop": "stage2a_cal", "iter": cal_i,
                        "action": "stop_honest_abstention", "reason": cal_stop_reason,
                        "score": cal_best_score,
                    })
                    self._record_decision(
                        "stage2a_cal", "stop_honest_abstention", reason=cal_stop_reason,
                        inputs={"iter": cal_i, "hard_codes": sorted(cur_cal_codes), "lab_unresolved": True},
                        candidate={"score": cal_best_score},
                    )
                    break
            rem_run = self._remaining_run_s()
            cal_reserve = max(600.0, float(self.cfg.run_deadline_s) * 0.28) if (self.cfg.run_deadline_s and self.cfg.run_deadline_s >= 3600) else 600.0
            if rem_run is not None and rem_run < cal_reserve:
                cal_stop_reason = "run_deadline_reserve"
                break
            cal_packet = dict(cal_rep)
            if resid_brief := self._calibration_residual_brief():
                cal_packet["calibration_residual_brief"] = resid_brief
            cal_fix_prompt = STAGE2A_REPAIR_PROMPT.format(verify_json=json.dumps(cal_packet, indent=2))
            if prev_cal_timed_out:
                cal_fix_prompt = (
                    "IMPORTANT CONTINUATION HANDOFF: Your previous Stage-2a pass stopped mid-flight after editing files on disk. "
                    "Inspect the edits you ALREADY made in `model/` first and run calibration cleanly rather than restarting.\n\n" + cal_fix_prompt
                )
            cal_res = self._call_builder(
                f"stage2a_cal_repair_{cal_i}", cal_fix_prompt, resume=True,
                budget=self._builder_cap(15.0 + 2.5 * cal_i, budget_scale, min_headroom=4.0),
                timeout_s=self._cal_stage_timeout(max_share_of_run=0.16, downstream_reserve_share=0.32),
                session_id=s2_session,
            )
            prev_cal_timed_out = bool(cal_res.get("timed_out"))
            cal_rep = self._run_verify(stage="cal")
            should_stop, cal_best_score, cal_rep, cal_stop_reason = self._evaluate_ratchet_step(
                "stage2a_cal", cal_i, cal_best_score, cal_best_snap, cal_rep, cal_res, "cal", record_trace=True,
            )
            self._write_calibration_dashboard(mid_run=True)
            if should_stop:
                break

        # Stage 2a G0 -> G1 Cross-Family Pre-Holdout Structural Autopsy & Repair (wired for FIT_AMPLITUDE_COLLAPSE!)
        cal_hfs = list(cal_rep.get("hard_failures") or [])
        cal_codes = set(
            cal_rep["hard_codes"] if (isinstance(cal_rep.get("hard_codes"), list) and len(cal_rep["hard_codes"]) == len(cal_hfs))
            else [verifier.classify_hard_failure_code(h) for h in cal_hfs]
        )
        g1_trigger_codes = verifier.STRUCTURAL_REPAIR_CODES | {"FIT_AMPLITUDE_COLLAPSE"}
        rem_g1 = self._remaining_run_s()
        if self.cfg.enable_g1_structural_autopsy and cal_stop_reason not in ("honest_structural_abstention", "stage2a_advisory_status_only") and not cal_rep.get("ok") and bool(cal_codes & g1_trigger_codes) and (rem_g1 is None or rem_g1 >= 2400):
            if not cal_best_snap.is_dir():
                self._save_snapshot(target_dir=cal_best_snap)
            amp_dir = _FIT_AMPLITUDE_DIRECTIVE if "FIT_AMPLITUDE_COLLAPSE" in cal_codes else ""
            xray_blk = self._calibration_xray_prompt_block()
            g1_packet = dict(cal_rep)
            if resid_brief := self._calibration_residual_brief():
                g1_packet["calibration_residual_brief"] = resid_brief
            g1_aut_res, _, _ = self._run_guarded_critic(
                "stage2a_g1_structural_autopsy",
                STAGE2A_G1_AUTOPSY_PROMPT.format(instruction=instruction, verify_json=json.dumps(g1_packet, indent=2)) + amp_dir + xray_blk,
                stage_label="stage2a_g1_autopsy", images=self._find_output_pngs(cal_only=True), budget=2.5, home_suffix="_g1_autopsy",
            )
            g1_md = ((g1_aut_res.get("final_text") or "").strip() or "Resolve every structural, convergence, discretization, or coupling hard failure in model/.") + amp_dir
            (self.log_dir / "stage2a_g1_structural_autopsy.md").write_text(g1_md + "\n", encoding="utf-8")
            s2_session = f"{s2_session}_g1"
            self._reset_builder_cost_window()
            pre_g1_codes = list(cal_rep.get("hard_codes") or [verifier.classify_hard_failure_code(m) for m in cal_hfs])
            pre_g1_m, pre_g1_c = self._snapshot_cal_inputs()
            g1_budget = self._builder_cap(16.0, budget_scale, min_headroom=6.0)
            g1_res = self._call_builder(
                "stage2a_g1_structural_repair",
                STAGE2A_G1_REPAIR_PROMPT.format(app_dir=str(self.app_dir), verify_json=json.dumps(g1_packet, indent=2), autopsy_md=g1_md),
                resume=False, budget=g1_budget, timeout_s=self._cal_stage_timeout(max_share_of_run=0.18, downstream_reserve_share=0.35),
                session_id=s2_session,
            )
            g1_res = self._resume_if_background_interrupted("stage2a_g1_structural_repair", g1_res, pre_g1_m, pre_g1_c, session_id=s2_session, budget=g1_budget)
            prev_cal_timed_out = bool(g1_res.get("timed_out"))
            cal_rep = self._run_verify(stage="cal")
            curr_g1_score = self._score_workspace_state(cal_rep)
            curr_g1_codes = list(cal_rep.get("hard_codes") or [verifier.classify_hard_failure_code(m) for m in (cal_rep.get("hard_failures") or [])])
            if cal_rep.get("ok"):
                cal_best_score, cal_stop_reason, self._g1_repair_status = curr_g1_score, "g1_structural_resolved", "resolved"
                self._save_snapshot(target_dir=cal_best_snap)
            else:
                g1_act, g1_rsn = evaluate_repair_progress(
                    cal_best_score, curr_g1_score, rel_tol=self.cfg.diminishing_returns_rel_tol,
                    prev_hard_codes=pre_g1_codes, curr_hard_codes=curr_g1_codes, allow_structural_wape_tradeoff=True,
                )
                self._repair_progress_log.append({"loop": "stage2a_g1_structural", "iter": 1, "action": g1_act, "reason": g1_rsn, "score": curr_g1_score})
                self._record_decision("stage2a_g1_structural", g1_act, reason=g1_rsn, inputs={"prev_score": cal_best_score, "prev_hard_codes": pre_g1_codes}, candidate={"curr_score": curr_g1_score, "curr_hard_codes": curr_g1_codes})
                if g1_act == "rollback_stop":
                    self._restore_snapshot(source_dir=cal_best_snap)
                    cal_rep, self._g1_repair_status = self._run_verify(stage="cal"), f"regressed_rolled_back:{g1_rsn}"
                else:
                    if g1_act == "continue_improved":
                        cal_best_score = curr_g1_score
                        self._save_snapshot(target_dir=cal_best_snap)
                    self._g1_repair_status = "residual_failures"

        calibration = _CalibrationState(
            verification=cal_rep, stop_reason=cal_stop_reason, timed_out=prev_cal_timed_out, session=s2_session, claims=primary_claims,
            consortium={
                "consortium_enabled": use_consortium, "consortium_b_fallback_used": consortium_b_fallback_used,
                "physics_critic_verdict": phys_crit_obj.get("verdict"), "consortium_autopsy_bytes": autopsy_bytes,
                "consortium_bakeoff": consortium_bakeoff, "upfront_lab": upfront_lab_summary,
            },
        )
        self._checkpoint("calibration_review", context, calibration)
        self._write_calibration_dashboard(mid_run=True)
        if self.cfg.stop_after == "calibration_review":
            self._record_decision("stop_after", "stop", reason="stopped_after_calibration_review")
            meta = self._flush_partial_meta(
                status="stopped_after_calibration_review", **calibration.consortium,
                cal_verify_ok=bool(cal_rep.get("ok")), cal_stop_reason=cal_stop_reason,
                verify_ok=bool(cal_rep.get("ok")), stage5_pub_brief_ok=False, stage5_pub_brief_bytes=0,
            )
            self._final_meta_written = True
            return meta
        return self._review_calibration(context, calibration, fresh_session=False)

    def _run_stage2a5_repair_pass(
        self, context: _RunContext, calibration: _CalibrationState, repair_tag: str, recheck_tag: str, prompt: str, *,
        use_fresh_frame: bool, is_pivotal_pass: bool, base_rev: dict[str, Any], base_findings: list[dict[str, Any]],
        cal_before: dict[str, Any], claim_meta: dict[str, dict[str, Any]], budget_base: float,
    ) -> tuple[dict[str, Any], dict[str, Any], bool]:
        """Unified bounded Stage 2a.5 pre-policy repair pass with Bug #1 clean-calibration acceptance guarantee."""
        snap_p = self.state_dir / f"{repair_tag}_base"
        self._save_snapshot(snap_p)
        pre_m, pre_c = self._snapshot_cal_inputs()
        run_session = f"{calibration.session}_bt" if (is_pivotal_pass and use_fresh_frame) else calibration.session
        rep_budget = self._builder_cap(budget_base, context.budget_scale, min_headroom=5.0)
        prompt_txt = self._checkpoint_prompt(context, cal_before, prompt) if use_fresh_frame else prompt
        if calibration.timed_out:
            prompt_txt = "IMPORTANT CONTINUATION HANDOFF: An earlier calibration pass stopped mid-flight. Inspect existing `model/` edits first and cap this repair at <= 2 focused cycles.\n\n" + prompt_txt
        stage_tmo = self._pivotal_backtrack_timeout() if is_pivotal_pass else self._cal_stage_timeout(max_share_of_run=0.16, downstream_reserve_share=0.35)
        rep_res = self._call_builder(
            repair_tag, prompt_txt, resume=not use_fresh_frame, budget=rep_budget,
            timeout_s=stage_tmo,
            session_id=run_session,
        )
        rep_res = self._resume_if_background_interrupted(repair_tag, rep_res, pre_m, pre_c, session_id=run_session, budget=rep_budget)
        calibration.timed_out = bool(rep_res.get("timed_out"))
        cal_after = self._run_verify(stage="cal")
        post_rev, cal_after = self._recheck_findings(
            recheck_tag, "pre-policy calibration", calibration.claims, base_findings, cal_after, stage="cal", post_repair_round=True,
        )

        prev_hards, after_hards = len(cal_before.get("hard_failures") or []), len(cal_after.get("hard_failures") or [])
        prev_det_ok, prev_codes, _ = self._deterministic_cal_ok(cal_before, calibration.claims)
        after_det_ok, after_codes, _ = self._deterministic_cal_ok(cal_after, calibration.claims)
        prev_glob = sum(1 for c in prev_codes if c not in _SCOPED_TOLERABLE_CODES)
        after_glob = sum(1 for c in after_codes if c not in _SCOPED_TOLERABLE_CODES)
        after_ok, prev_ok = bool(cal_after.get("ok")), bool(cal_before.get("ok")) and prev_det_ok
        no_sev_reg = bool(
            after_glob <= prev_glob
            and after_hards <= prev_hards
            and (not prev_ok or after_ok)
            and (not prev_det_ok or after_det_ok)
        )

        def _is_synth(rid: Any) -> bool:
            return str(rid or "").startswith(("stage2a5_finding_recheck:", "stage2a5_pivotal_backtrack_recheck:"))

        prev_open, new_open = set(base_rev.get("open_pivotal_fixable") or []), set(post_rev.get("open_pivotal_fixable") or [])
        prev_open_real, new_open_real = {r for r in prev_open if not _is_synth(r)}, {r for r in new_open if not _is_synth(r)}
        prev_blk, new_blk = set(base_rev.get("pivotal_blocked_claims") or []), set(post_rev.get("pivotal_blocked_claims") or [])
        prior_dir_closed = {
            it.get("review_id") for it in (base_rev.get("findings") or [])
            if it.get("review_id") in (prev_open_real - new_open_real) and str(it.get("decision_impact") or "").strip().lower() in ("pivotal", "pivotal_direction")
        }
        new_dir_added = {
            it.get("review_id") for it in (post_rev.get("findings") or [])
            if it.get("review_id") in (new_open_real - prev_open_real) and str(it.get("decision_impact") or "").strip().lower() in ("pivotal", "pivotal_direction")
        }

        # Bug #1 CRITICAL ACCEPTANCE FIX + #557 #1 strict monotonic non-regression on open pivotal count:
        # NEVER keep a pass whose total or real open pivotal count grew (e.g. 3 -> 4).
        no_open_reg = bool(len(new_open_real) <= len(prev_open_real) and len(new_open) <= len(prev_open))
        cal_became_ok = bool(after_ok and not prev_ok and (not is_pivotal_pass or no_open_reg))
        clean_cal = bool(
            after_ok and after_hards == 0 and prev_ok
            and len(new_blk) <= len(prev_blk) and no_open_reg
        )
        hards_reduced = bool(after_hards < prev_hards and no_sev_reg and no_open_reg)
        blocked_reduced = bool(len(new_blk) < len(prev_blk) and no_sev_reg and no_open_reg)
        real_open_reduced = bool(len(new_open_real) < len(prev_open_real) and no_open_reg and len(new_blk) <= len(prev_blk) and no_sev_reg)
        dir_downgraded = bool(prior_dir_closed and not new_dir_added and no_open_reg and len(new_blk) <= len(prev_blk) and no_sev_reg)
        accepted = bool(clean_cal or cal_became_ok or hards_reduced or blocked_reduced or real_open_reduced or dir_downgraded)

        if cal_became_ok:
            reason = "calibration_verified_ok"
        elif blocked_reduced or real_open_reduced or dir_downgraded:
            reason = "pivotal_issue_resolved_or_bounded"
        elif hards_reduced:
            reason = "hard_failures_reduced"
        elif clean_cal:
            reason = "clean_calibration_preserved"
        else:
            reason = "pivotal_issue_remained_open" if is_pivotal_pass else "no_verified_improvement"

        action = "keep" if accepted else "rollback_stop"
        self._repair_progress_log.append({
            "loop": repair_tag, "iter": 1, "action": action, "reason": reason,
            "before_open_pivotal": sorted(prev_open), "after_open_pivotal": sorted(new_open),
        })
        self._record_decision(
            repair_tag, action, reason=reason,
            inputs={"prev_hards": prev_hards, "prev_det_ok": prev_det_ok, "before_open_pivotal": sorted(prev_open_real), "before_blocked_claims": sorted(prev_blk)},
            candidate={"after_ok": after_ok, "after_hards": after_hards, "after_open_pivotal": sorted(new_open_real), "after_blocked_claims": sorted(new_blk), "evidence_limited_ids": list(post_rev.get("evidence_limited_ids") or [])},
        )
        if accepted:
            self._write_calibration_dashboard(mid_run=True)
            return post_rev, cal_after, bool(is_pivotal_pass)

        self._restore_snapshot(snap_p, exact=True)
        cal_restored = self._run_verify(stage="cal")
        reverted = [dict(it) for it in (base_rev.get("findings") or []) if isinstance(it, dict)]
        r_det_ok, _, r_cavs = self._deterministic_cal_ok(cal_restored, calibration.claims)
        r_fork = {**(base_rev.get("fork_invariance") if isinstance(base_rev.get("fork_invariance"), dict) else {}), **self._extract_fork_invariance(cal_restored, calibration.claims)}
        rolled_rev = claim_review.assess_claims(
            calibration.claims, reverted, {"verdict": "SKIPPED"}, source=f"{repair_tag}_rolled_back",
            verification=cal_restored, claim_meta=claim_meta,
            fork_invariance=r_fork or None, deterministic_calibration_ok=r_det_ok,
            soft_caveats=r_cavs, preserve_existing_statuses=True,
        )
        self._write_calibration_dashboard(mid_run=True)
        return rolled_rev, cal_restored, True

    def _review_calibration(self, context: _RunContext, calibration: _CalibrationState, *, fresh_session: bool) -> dict[str, Any]:
        instruction, is_deep = context.instruction, context.is_deep
        cal_rep = calibration.verification
        claim_meta = self._active_claim_metadata()
        claim_scope_prompt = claim_review.scope_prompt(calibration.claims, claim_meta=claim_meta)
        review_start_cost = compute_exact_total_cost(self.stages, self.cfg.builder)[2]

        guard_snap_2a5 = self.state_dir / "critic_guard_snapshot"
        self._save_snapshot(target_dir=guard_snap_2a5)
        cal_imgs, cal_vjson = self._find_output_pngs(cal_only=True), json.dumps(cal_rep, indent=2)
        xray_blk = self._calibration_xray_prompt_block()
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
            f_vis = ex.submit(self._call_critic, "stage2a_visual_cal_critic", CAL_VISUAL_CRITIC_PROMPT.format(instruction=instruction, verify_json=cal_vjson) + xray_blk + claim_scope_prompt, images=cal_imgs, budget=2.0, home_suffix="_cal_vis")
            f_mech = ex.submit(self._call_critic, "stage2a5_mech_benchmark_critic", STAGE2A_MECH_CRITIC_PROMPT.format(instruction=instruction, verify_json=cal_vjson) + (DEEP_STAGE2A5_ADDENDUM if is_deep else "") + self._format_intervention_contract_note() + xray_blk + claim_scope_prompt, images=[], budget=2.5 if is_deep else 2.0, home_suffix="_cal_mech") if self.cfg.enable_stage2a5_mech_gate else None
            cal_vis_res, cal_mech_res = f_vis.result(), (f_mech.result() if f_mech is not None else {"final_text": ""})

        if self._handle_critic_mutations([("stage2a_visual_cal_critic", cal_vis_res), ("stage2a5_mech_benchmark_critic", cal_mech_res)], stage_label="stage2a5", restore_from_snapshot=False):
            self._restore_snapshot(source_dir=guard_snap_2a5, exact=True)
            cal_rep = self._run_verify(stage="cal")

        cal_vis_obj = _parse_critic_verdict(cal_vis_res, "cal_visual")
        cal_mech_obj = _parse_critic_verdict(cal_mech_res, "cal_mech") if self.cfg.enable_stage2a5_mech_gate else {"verdict": "SKIPPED", "summary": "Stage 2a.5 mech gate disabled", "critical_issues": []}
        pre_policy_high = [
            {**it, "pre_policy_gate": src_tag}
            for src_tag, obj in (("visual", cal_vis_obj), ("mech", cal_mech_obj))
            for it in [x for x in (obj.get("critical_issues") or []) if isinstance(x, dict) and str(x.get("severity") or "HIGH").upper() == "HIGH"]
        ]
        (self.app_dir / "cal_pre_policy_critique.json").write_text(json.dumps({"visual": cal_vis_obj, "mechanistic": cal_mech_obj, "merged_high": pre_policy_high}, indent=2), encoding="utf-8")

        raw_pre_findings = [issue for src, crit in (("pre_policy_visual", cal_vis_obj), ("pre_policy_mechanistic", cal_mech_obj)) for issue in claim_review.high_findings(src, crit)]
        for src, crit in (("pre_policy_visual", cal_vis_obj), ("pre_policy_mechanistic", cal_mech_obj)):
            if str(crit.get("verdict") or "").upper() == "ERROR":
                raw_pre_findings.append({"review_id": f"{src}:error", "review_source": src, "severity": "HIGH", "claim": f"Pre-policy specialist critic '{src}' unavailable (ERROR); calibration review incomplete.", "scope_known": False, "decision_impact": "non_pivotal", "root_cause": "review_unavailable"})
        pre_findings = claim_review.deduplicate_findings(raw_pre_findings)
        seen_rids = {f["review_id"] for f in pre_findings}
        for pf in claim_review.pivotal_target_findings(cal_rep):
            if pf["review_id"] not in seen_rids:
                pre_findings.append(pf)
                seen_rids.add(pf["review_id"])
        if not pre_findings and not cal_rep.get("ok"):
            pre_findings = claim_review.high_findings("calibration_verifier", {"verdict": "REVISE", "summary": "Calibration verification failed and needs a finding-specific diagnosis."})

        base_det_ok, _, base_cavs = self._deterministic_cal_ok(cal_rep, calibration.claims)
        base_fork = self._extract_fork_invariance(cal_rep, calibration.claims)
        baseline_review = claim_review.assess_claims(
            calibration.claims, pre_findings, {"verdict": "SKIPPED"}, source="stage2a5_baseline",
            verification=cal_rep, claim_meta=claim_meta, fork_invariance=base_fork or None,
            deterministic_calibration_ok=base_det_ok, soft_caveats=base_cavs,
        )
        need_pre_repair = bool(pre_policy_high and (str(cal_vis_obj.get("verdict") or "").upper() == "REVISE" or str(cal_mech_obj.get("verdict") or "").upper() == "REVISE"))
        consolidate_s2a5 = self.cfg.consolidate_stage2a5_repairs is not False
        baseline_open_pivotal = [
            it for it in (baseline_review.get("findings") or [])
            if it.get("status") == "open" and claim_review.is_pivotal_impact(it.get("decision_impact")) and it.get("root_cause") == "fixable_formulation_or_data"
        ]

        # Consolidated single-pass Stage 2a.5 (v4.6.0 / v4.8.2): deduplicate visual & mech critics and
        # pass ALL deduplicated open pivotal findings (not a blind [:4] slice!) to ONE unified backtrack.
        if consolidate_s2a5 and need_pre_repair and baseline_open_pivotal:
            if self._has_stage2a5_budget(min_reserve_share=0.25):
                bt_packet: dict[str, Any] = {
                    "open_pivotal_findings": baseline_open_pivotal[:16],
                    "pivotal_target_results": (cal_rep.get("metrics") or {}).get("pivotal_target_results") or [],
                    "calibration_hard_failures": cal_rep.get("hard_failures") or [],
                }
                if pre_policy_high:
                    bt_packet["visual_summary"] = cal_vis_obj.get("summary")
                    bt_packet["mechanistic_summary"] = cal_mech_obj.get("summary")
                    bt_packet["critical_issues"] = pre_findings[:16]
                if resid_brief := self._calibration_residual_brief():
                    bt_packet["calibration_residual_brief"] = resid_brief
                pre_review, cal_rep, fresh_session = self._run_stage2a5_repair_pass(
                    context, calibration, "stage2a5_pivotal_backtrack", "stage2a5_pivotal_backtrack_recheck",
                    STAGE2A5_PIVOTAL_BACKTRACK_PROMPT.format(pivotal_json=json.dumps(bt_packet, indent=2)),
                    use_fresh_frame=True, is_pivotal_pass=True, base_rev=baseline_review,
                    base_findings=baseline_review["findings"], cal_before=cal_rep, claim_meta=claim_meta, budget_base=26.0,
                )
            else:
                pre_review, cal_rep = self._recheck_findings("stage2a5_finding_recheck", "pre-policy calibration", calibration.claims, pre_findings, cal_rep, stage="cal")
        else:
            # Non-pivotal visual/mech findings (or legacy 2-pass mode when consolidate_stage2a5_repairs=False)
            if need_pre_repair and self._has_stage2a5_budget():
                pre_packet: dict[str, Any] = {
                    "visual_summary": cal_vis_obj.get("summary"),
                    "mechanistic_summary": cal_mech_obj.get("summary"),
                    "critical_issues": pre_findings[:16],
                }
                if resid_brief := self._calibration_residual_brief():
                    pre_packet["calibration_residual_brief"] = resid_brief
                pre_prompt = STAGE2A_REPAIR_PROMPT.format(verify_json=json.dumps(pre_packet, indent=2))
                pre_review, cal_rep, fresh_session = self._run_stage2a5_repair_pass(
                    context, calibration, "stage2a5_pre_policy_repair", "stage2a5_finding_recheck", pre_prompt,
                    use_fresh_frame=fresh_session, is_pivotal_pass=False, base_rev=baseline_review,
                    base_findings=pre_findings, cal_before=cal_rep, claim_meta=claim_meta, budget_base=22.0,
                )
            else:
                pre_review, cal_rep = self._recheck_findings("stage2a5_finding_recheck", "pre-policy calibration", calibration.claims, pre_findings, cal_rep, stage="cal")

            open_pivotal = [
                it for it in (pre_review.get("findings") or [])
                if it.get("status") == "open" and claim_review.is_pivotal_impact(it.get("decision_impact")) and it.get("root_cause") == "fixable_formulation_or_data"
            ]
            if open_pivotal and self._has_stage2a5_budget(min_reserve_share=0.25):
                bt_packet = {
                    "open_pivotal_findings": open_pivotal[:3],
                    "pivotal_target_results": (cal_rep.get("metrics") or {}).get("pivotal_target_results") or [],
                    "calibration_hard_failures": cal_rep.get("hard_failures") or [],
                }
                if resid_brief := self._calibration_residual_brief():
                    bt_packet["calibration_residual_brief"] = resid_brief
                pre_review, cal_rep, fresh_session = self._run_stage2a5_repair_pass(
                    context, calibration, "stage2a5_pivotal_backtrack", "stage2a5_pivotal_backtrack_recheck",
                    STAGE2A5_PIVOTAL_BACKTRACK_PROMPT.format(pivotal_json=json.dumps(bt_packet, indent=2)),
                    use_fresh_frame=True, is_pivotal_pass=True, base_rev=pre_review,
                    base_findings=pre_review["findings"], cal_before=cal_rep, claim_meta=claim_meta, budget_base=26.0,
                )

        (self.log_dir / "pre_policy_claim_review.json").write_text(json.dumps(pre_review, indent=2), encoding="utf-8")
        calibration.verification, calibration.review = cal_rep, pre_review
        calibration.visual_verdict, calibration.mechanistic_verdict = cal_vis_obj.get("verdict"), cal_mech_obj.get("verdict")
        calibration.n_high = len(pre_policy_high)
        calibration.review_cost_usd = round(compute_exact_total_cost(self.stages, self.cfg.builder)[2] - review_start_cost, 4)

        policy_admitted, gate_reason = self._policy_gate_decision(
            cal_rep, pre_review, calibration.claims,
            claim_meta=claim_meta,
            stage2a_advisory_only=self._stage2a_status_advisory_only(cal_rep),
        )
        self._record_decision(
            "policy_gate", "admit" if policy_admitted else "block", reason=gate_reason,
            inputs={
                "cal_ok": bool(cal_rep.get("ok")), "hard_codes": list(cal_rep.get("hard_codes") or []),
                "study_admission": pre_review.get("study_admission"), "claim_tiers": dict(pre_review.get("claim_tiers") or {}),
                "tier_counts": dict(pre_review.get("tier_counts") or {}), "open_pivotal_fixable": list(pre_review.get("open_pivotal_fixable") or []),
                "evidence_limited_ids": list(pre_review.get("evidence_limited_ids") or []), "pivotal_blocked_claims": list(pre_review.get("pivotal_blocked_claims") or []),
            },
        )
        if policy_admitted:
            self._checkpoint("policy", context, calibration)
        return self._run_policy(context, calibration, fresh_session=fresh_session)

    @staticmethod
    def _extract_hard_codes(cal_rep: dict[str, Any]) -> tuple[list[str], list[str]]:
        hard_msgs = [str(m).strip() for m in (cal_rep.get("hard_failures") or []) if str(m).strip()]
        raw_codes = [str(c).strip() for c in (cal_rep.get("hard_codes") or []) if str(c).strip()]
        if hard_msgs:
            classified = [verifier.classify_hard_failure_code(m) for m in hard_msgs]
            hard_codes = [
                raw_codes[i] if (len(raw_codes) == len(hard_msgs) and raw_codes[i] and raw_codes[i] != "OTHER_HARD_FAILURE") else classified[i]
                for i in range(len(hard_msgs))
            ]
        else:
            hard_codes = raw_codes
        return hard_msgs, hard_codes

    @staticmethod
    def _conv_ess_soft_eligible(cal_rep: dict[str, Any]) -> bool:
        """True iff CONV_ESS hard failure(s) meet floors (>=20 synth/fold, >=50 prod) with primary_wape <= 0.25 and no catastrophic defects."""
        hard_msgs, hard_codes = V3Orchestrator._extract_hard_codes(cal_rep)
        if "CONV_ESS" not in hard_codes:
            return False
        cal_m = cal_rep.get("metrics") if isinstance(cal_rep.get("metrics"), dict) else {}
        primary_wape = next((v for k in ("primary_wape", "rolling_origin_wape", "free_run_wape", "train_wape") if (v := _to_float_safe(cal_m.get(k))) is not None), None)
        post_ess = _to_float_safe(cal_m.get("posterior_ess"))
        post_ess_path = str(cal_m.get("posterior_ess_min_path") or "").lower()
        synth_ess = _to_float_safe(cal_m.get("synthetic_recovery_min_ess"))
        fold_ess = _to_float_safe(cal_m.get("min_rolling_fold_ess"))
        est_fold_ess = _to_float_safe((cal_m.get("ensemble_stacking_audit") if isinstance(cal_m.get("ensemble_stacking_audit"), dict) else {}).get("min_fold_ess"))
        post_rhat = _to_float_safe(cal_m.get("posterior_rhat"))

        if primary_wape is None or not math.isfinite(primary_wape) or primary_wape > 0.25:
            return False
        if (post_rhat is not None and (not math.isfinite(post_rhat) or post_rhat > 1.20)) or any(_CRASHED_NAN_RE.search(m) for m in hard_msgs) or any(c in _CATASTROPHIC_CAL_CODES for c in hard_codes):
            return False
        if post_ess is not None and (post_ess < (20.0 if _SYNTH_FOLD_ESS_RE.search(post_ess_path) else 50.0)):
            return False
        if any(v is not None and v < 20.0 for v in (synth_ess, fold_ess, est_fold_ess)):
            return False
        for idx, code in enumerate(hard_codes):
            if code != "CONV_ESS":
                continue
            msg = hard_msgs[idx] if idx < len(hard_msgs) else ""
            m_val = _ESS_NUM_RE.search(msg)
            ess_v = float(m_val.group(1)) if m_val else None
            if _SYNTH_FOLD_ESS_RE.search(f"{msg} {post_ess_path}"):
                eff = ess_v if ess_v is not None else next((v for v in (synth_ess, fold_ess, est_fold_ess, post_ess) if v is not None), None)
                if eff is None or eff < 20.0:
                    return False
            else:
                eff = ess_v if ess_v is not None else post_ess
                if eff is None or eff < 50.0:
                    return False
        return True

    @staticmethod
    def _has_soft_ess_warning_metrics(cal_rep: dict[str, Any]) -> bool:
        cal_m = cal_rep.get("metrics") if isinstance(cal_rep.get("metrics"), dict) else {}
        post_ess = _to_float_safe(cal_m.get("posterior_ess"))
        post_ess_path = str(cal_m.get("posterior_ess_min_path") or "").lower()
        synth_ess = _to_float_safe(cal_m.get("synthetic_recovery_min_ess"))
        fold_ess = _to_float_safe(cal_m.get("min_rolling_fold_ess"))
        est_fold_ess = _to_float_safe((cal_m.get("ensemble_stacking_audit") if isinstance(cal_m.get("ensemble_stacking_audit"), dict) else {}).get("min_fold_ess"))
        deep_st = str(cal_m.get("deep_ess_status") or "").strip().lower()
        prod_floor = 20.0 if _SYNTH_FOLD_ESS_RE.search(post_ess_path) else 50.0
        return bool(
            (post_ess is not None and prod_floor <= post_ess < 200.0)
            or any(v is not None and 20.0 <= v < 200.0 for v in (synth_ess, fold_ess, est_fold_ess))
            or deep_st == "below_hard_floor"
        )

    def _stage2a_status_advisory_only(self, cal_rep: dict[str, Any] | None = None) -> bool | None:
        """Return whether `output/calibration.json` verdict containers are strictly advisory-only (not abstention/incomplete)."""
        from v3._verifier.calibration import is_stage2a_verdict_advisory_only

        cal_p = self.app_dir / "output" / "calibration.json"
        if cal_p.is_file() and not cal_p.is_symlink():
            try:
                cdoc = json.loads(cal_p.read_text(encoding="utf-8", errors="replace"))
            except Exception:
                return False
            return is_stage2a_verdict_advisory_only(cdoc)
        cal_m = cal_rep.get("metrics") if isinstance(cal_rep, dict) and isinstance(cal_rep.get("metrics"), dict) else {}
        if "stage2a_status_advisory_only" in cal_m:
            return bool(cal_m["stage2a_status_advisory_only"])
        return None

    @staticmethod
    def _deterministic_cal_ok(
        cal_rep: dict[str, Any],
        primary_claims: dict[str, str],
        *,
        stage2a_advisory_only: bool | None = None,
    ) -> tuple[bool, list[str], list[str]]:
        """Return `(det_cal_ok, hard_codes, soft_caveats)` aligned with calibration.py (>=20 synth/fold, >=50 prod)."""
        hard_msgs, hard_codes = V3Orchestrator._extract_hard_codes(cal_rep)
        if cal_rep.get("ok"):
            return True, hard_codes, (["conv_ess_soft_caveat"] if V3Orchestrator._has_soft_ess_warning_metrics(cal_rep) else [])

        cal_m = cal_rep.get("metrics") if isinstance(cal_rep.get("metrics"), dict) else {}
        primary_wape = next((v for k in ("primary_wape", "rolling_origin_wape", "free_run_wape", "train_wape") if (v := _to_float_safe(cal_m.get(k))) is not None), None)
        post_rhat = _to_float_safe(cal_m.get("posterior_rhat"))
        catastrophic_wape = bool(primary_wape is not None and (not math.isfinite(primary_wape) or primary_wape > 0.50))
        catastrophic_rhat = bool(post_rhat is not None and (not math.isfinite(post_rhat) or post_rhat > 1.20))
        crashed_nan = any(_CRASHED_NAN_RE.search(m) for m in hard_msgs)

        eff_adv = (
            stage2a_advisory_only
            if stage2a_advisory_only is not None
            else (bool(cal_m["stage2a_status_advisory_only"]) if "stage2a_status_advisory_only" in cal_m else True)
        )
        base_tolerable = set(_SCOPED_TOLERABLE_CODES)
        if not eff_adv:
            base_tolerable.discard("STAGE2A_STATUS_NOT_READY")
        non_scoped = [c for c in hard_codes if c not in base_tolerable]
        conv_ess_soft = bool(non_scoped and all(c == "CONV_ESS" for c in non_scoped) and V3Orchestrator._conv_ess_soft_eligible(cal_rep))
        tolerable = base_tolerable | ({"CONV_ESS"} if conv_ess_soft else set())
        blocking_codes = [c for c in hard_codes if c not in tolerable]
        det_cal_ok = bool(
            hard_codes and not blocking_codes and not (catastrophic_wape or catastrophic_rhat or crashed_nan)
            and (bool(primary_claims) or "PIVOTAL_TARGET_MISS" not in hard_codes)
        )
        has_ess_cav = conv_ess_soft or (det_cal_ok and V3Orchestrator._has_soft_ess_warning_metrics(cal_rep))
        soft_caveats = (
            (["conv_ess_soft_caveat"] if has_ess_cav else [])
            + (["stage2a_status_not_ready"] if ("STAGE2A_STATUS_NOT_READY" in hard_codes and eff_adv) else [])
        )
        return det_cal_ok, hard_codes, soft_caveats

    @staticmethod
    def _policy_gate_decision(
        cal_rep: dict[str, Any], pre_review: dict[str, Any], primary_claims: dict[str, str],
        *, claim_meta: dict[str, dict[str, Any]] | None = None,
        stage2a_advisory_only: bool | None = None,
    ) -> tuple[bool, str]:
        """Three-tier pre-policy gate: admit high_confidence/directional_conditional claims, downgrade soft CONV_ESS."""
        det_cal_ok, hard_codes, soft_caveats = V3Orchestrator._deterministic_cal_ok(
            cal_rep, primary_claims, stage2a_advisory_only=stage2a_advisory_only,
        )
        if not det_cal_ok:
            cal_m = cal_rep.get("metrics") if isinstance(cal_rep.get("metrics"), dict) else {}
            eff_adv = (
                stage2a_advisory_only
                if stage2a_advisory_only is not None
                else (bool(cal_m["stage2a_status_advisory_only"]) if "stage2a_status_advisory_only" in cal_m else True)
            )
            if not eff_adv and set(hard_codes) == {"STAGE2A_STATUS_NOT_READY"}:
                return False, "stage2a_explicit_abstention_or_incomplete"
            return False, "generic_calibration_failed"
        has_conv_ess_cav = "conv_ess_soft_caveat" in soft_caveats
        has_s2a_cav = "stage2a_status_not_ready" in soft_caveats
        if primary_claims:
            if pre_review.get("all_claims_pivotal_blocked"):
                return False, "all_claims_pivotal_blocked"
            if pre_review.get("all_policy_claims_pivotal_blocked"):
                return False, "all_policy_claims_pivotal_blocked"
            # Issue #557 #2: Fail closed BEFORE holdout unlock when pre-policy claim review explicitly blocks study_admission
            # or when stage2a5 ended in rollback_stop leaving unresolved engine-scope HIGH pivotal blockers.
            if str(pre_review.get("study_admission") or "").strip().lower() in ("block", "blocked", "blocked_calibration", "calibration_blocked"):
                return False, "stage2a5_study_admission_blocked"
            if str(pre_review.get("source") or "").strip().endswith("_rolled_back") and pre_review.get("open_pivotal_fixable"):
                open_ids = set(pre_review.get("open_pivotal_fixable") or [])
                engine_open = [
                    it for it in (pre_review.get("findings") or [])
                    if isinstance(it, dict)
                    and it.get("review_id") in open_ids
                    and str(it.get("severity") or "HIGH").upper() == "HIGH"
                    and (
                        str(it.get("defect_scope") or "").strip().lower() in ("model_or_policy", "engine", "calibration", "")
                        or str(it.get("review_source") or "").strip().lower() in ("pre_policy_mechanistic", "pre_policy_visual", "calibration_verifier")
                    )
                ]
                typed_policy_claims = {
                    c for c in primary_claims
                    if str(((claim_meta or {}).get(c) or {}).get("claim_type") or "").strip().lower() in claim_review.POLICY_CLAIM_TYPES
                }
                policy_claims_set = typed_policy_claims or {
                    c for c in primary_claims
                    if str(((claim_meta or {}).get(c) or {}).get("claim_type") or "").strip().lower() != "empirical_forensic"
                } or set(primary_claims)
                tier_map = pre_review.get("claim_tiers") if isinstance(pre_review.get("claim_tiers"), dict) else {}
                engine_open_affected = {
                    c for it in engine_open
                    for c in (it.get("affected_claims") or [])
                    if isinstance(c, str)
                }
                engine_open_direction_affected = {
                    c for it in engine_open
                    if str(it.get("decision_impact") or "").strip().lower() != "pivotal_magnitude"
                    for c in (it.get("affected_claims") or [])
                    if isinstance(c, str)
                }
                # v4.8.2: Admit clean unaffected policy claims even when a benign soft caveat (e.g. fold ESS)
                # capped them at `directional_conditional`, or declared `directional_policy` claims graded
                # `directional_conditional` with zero `pivotal_direction` engine blockers, while still
                # blocking if EVERY policy claim is hit by a disqualifying engine bug (#559 test_557 /
                # quantitative_policy withheld) or an unmapped pivotal_direction engine bug remains.
                unblocked_clean_policy = [
                    c for c in policy_claims_set
                    if tier_map.get(c) == "high_confidence"
                    or (
                        tier_map.get(c) == "directional_conditional"
                        and (
                            c not in engine_open_affected
                            or (
                                str(((claim_meta or {}).get(c) or {}).get("claim_type") or "").strip().lower() == "directional_policy"
                                and c not in engine_open_direction_affected
                            )
                        )
                    )
                ]
                has_global_engine_blocker = any(
                    (not it.get("scope_known", True) or not (it.get("affected_claims") or []))
                    and str(it.get("decision_impact") or "").strip().lower() != "pivotal_magnitude"
                    for it in engine_open
                )
                if engine_open and (has_global_engine_blocker or not unblocked_clean_policy):
                    return False, "stage2a5_engine_blockers_unresolved"
            piv_results = (cal_rep.get("metrics") or {}).get("pivotal_target_results") or []
            failed_claims = {
                c for r in piv_results if isinstance(r, dict) and r.get("identifiable_from_data", True) and not r.get("passed", True)
                for c in (r.get("claims") or []) if c in primary_claims
            }
            policy_claims = {c for c in primary_claims if str(((claim_meta or {}).get(c) or {}).get("claim_type") or "").strip().lower() != "empirical_forensic"}
            if failed_claims and failed_claims >= (policy_claims or set(primary_claims)):
                return False, "all_claims_pivotal_target_missed"
            if pre_review.get("pivotal_blocked_claims") or failed_claims:
                return True, "scoped_partial_claims"
            if pre_review.get("magnitude_caveated_claims"):
                return True, "admitted_magnitude_caveated"
            if has_conv_ess_cav:
                return True, "admitted_conv_ess_caveat"
            if has_s2a_cav:
                return True, "admitted_stage2a_caveat"
            if pre_review.get("study_admission") == "admit_scoped" or int((pre_review.get("tier_counts") or {}).get("directional_conditional", 0)) > 0:
                return True, "admit_scoped"
            return True, "admitted"
        if pre_review.get("open_pivotal_fixable"):
            return False, "pivotal_issue_unresolved"
        if has_conv_ess_cav:
            return True, "admitted_conv_ess_caveat"
        return (True, "admitted_stage2a_caveat") if has_s2a_cav else (True, "admitted")

    def _write_host_policy_gate_artifact(
        self, *, policy_admitted: bool, gate_reason: str, cal_rep: dict[str, Any], review: dict[str, Any] | None = None,
    ) -> None:
        """Write host-authoritative `output/policy_gate.json` WITHOUT mutating `output/calibration.json`."""
        out_dir = self.app_dir / "output"
        if out_dir.is_symlink():
            return
        try:
            out_dir.mkdir(parents=True, exist_ok=True)
            cal_m = cal_rep.get("metrics") if isinstance(cal_rep.get("metrics"), dict) else {}
            s2a_adv = self._stage2a_status_advisory_only(cal_rep)
            _, _, soft_cavs = self._deterministic_cal_ok(
                cal_rep, (review or {}).get("claims") or {}, stage2a_advisory_only=s2a_adv,
            )
            payload: dict[str, Any] = {
                "policy_admitted": bool(policy_admitted), "ready_for_policy_runs": bool(policy_admitted),
                "policy_gate_reason": str(gate_reason), "cal_verify_ok": bool(cal_rep.get("ok")),
                "posterior_rhat": cal_m.get("posterior_rhat"), "posterior_rhat_borderline": bool(cal_m.get("posterior_rhat_borderline")),
                "hard_codes": list(cal_rep.get("hard_codes") or []), "soft_caveats": soft_cavs,
                "conv_ess_soft_caveat": "conv_ess_soft_caveat" in soft_cavs,
                "scoped_exploratory_override": bool(policy_admitted and "stage2a_status_not_ready" in soft_cavs and s2a_adv is not False),
                "study_admission": "block" if not policy_admitted else ((review or {}).get("study_admission") or ("admit_scoped" if gate_reason != "admitted" else "admit")),
            }
            if isinstance(review, dict):
                if isinstance(review.get("claim_tiers"), dict):
                    payload["claim_tiers"] = dict(review["claim_tiers"])
                if isinstance(review.get("tier_counts"), dict):
                    payload["tier_counts"] = dict(review["tier_counts"])
            dst, tmp = out_dir / "policy_gate.json", out_dir / ".policy_gate.json.tmp"
            tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
            os.replace(tmp, dst)
        except OSError:
            pass

    def _run_verify_fix_and_commit(
        self, tag: str, vrep: dict[str, Any], s2_session: str, budget_base: float, budget_scale: float,
        min_headroom: float, *, timed_out_handoff: bool = False,
    ) -> dict[str, Any]:
        if not vrep.get("ok") and not self._can_publish_with_caveats(vrep):
            fix_prompt = STAGE3_REPAIR_PROMPT.format(verify_json=json.dumps(vrep, indent=2))
            if timed_out_handoff:
                fix_prompt = "IMPORTANT RUNTIME GUARD & CONTINUATION HANDOFF: Your prior repair TIMED OUT mid-flight after editing files on disk. Inspect existing edits first and run `model/reproduce.py` cleanly.\n\n" + fix_prompt
            self._call_builder(tag, fix_prompt, resume=True, budget=self._builder_cap(budget_base, budget_scale, min_headroom=min_headroom), session_id=s2_session, effort="low")
            vrep = self._run_verify(stage="full")
        if vrep.get("ok") or self._can_publish_with_caveats(vrep):
            self._save_snapshot()
        elif self._restore_snapshot():
            vrep = self._run_verify(stage="full")
        return vrep

    def _calibration_xray_prompt_block(self) -> str:
        """Best-effort compact (~2-3 KB) host orientation index for Stage-2a critics & G1 autopsy."""
        try:
            from v3.calibration_dashboard import build_critic_diagnostic_digest
            led = self._seal_mgr.load_ledger() if self.cfg.enable_holdout_seal else {"configured": False, "currently_sealed": False, "seal_status": "not_configured"}
            return build_critic_diagnostic_digest(self.app_dir, log_dir=self.log_dir, seal_ledger=led)
        except Exception:
            return ""

    def _export_host_seal_ledger(self, seal_led: dict[str, Any] | None = None) -> None:
        """Atomically persist the authoritative host holdout-seal ledger into `log_dir` for live observers."""
        try:
            led = seal_led if isinstance(seal_led, dict) else self._seal_mgr.load_ledger()
            if not isinstance(led, dict):
                return
            dst = self.log_dir / "holdout_seal_ledger.json"
            if self.log_dir.is_symlink() or dst.is_symlink():
                return
            fd, tmp_name = tempfile.mkstemp(prefix=".seal_led_", suffix=".tmp", dir=str(self.log_dir))
            tmp_p = Path(tmp_name)
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as fh:
                    fh.write(json.dumps(led, indent=2))
                os.replace(str(tmp_p), str(dst))
            finally:
                if tmp_p.exists():
                    try:
                        tmp_p.unlink()
                    except OSError:
                        pass
        except Exception:
            pass

    def _calibration_residual_brief(self) -> dict[str, Any]:
        """Residual-focused handoff packet across Stage-2a/2a.5 repair rounds (strictly pre-holdout safe).

        Gives each repair round a clear view of what remains unsolved without dictating edits:
          - Posterior flags (degenerate state, boundary crowding >=10%, R-hat>1.05/inf, ESS<200, Tail-ESS<100, |r|>=0.70 collinear pairs, flagged chains)
          - Hardest-to-fit pre-holdout streams (top 6 by WAPE + 95% CI coverage & out-of-band misses)
          - Hypothesis-level pivotal target values (observed vs stacked vs H1 vs H2, preserving all periods)
          - Prior repair rounds & rollback history (so round k+1 targets remaining residuals instead of repeating rolled-back edits)
        """
        out: dict[str, Any] = {}
        try:
            from v3.calibration_dashboard import (
                _confine_regular_file,
                _extract_posterior_diagnostics,
                _is_confined_dir,
                _load_fit_series,
                _safe_json,
            )
        except Exception:
            return out

        out_dir = self.app_dir / "output"
        # 1. Posterior identifiability, convergence, collinearity & chain flags (isolated; symlink-confined; allow_holdout=False)
        try:
            if _is_confined_dir(self.app_dir, out_dir):
                cal_p = _confine_regular_file(out_dir, "calibration.json")
                cal_d = _safe_json(cal_p) if cal_p is not None else {}
                post = _extract_posterior_diagnostics(self.app_dir, cal_d, allow_holdout=False)
                if post.get("present") and isinstance(post.get("hypotheses"), dict):
                    hyp_brief: dict[str, Any] = {}
                    for hl, hd in post["hypotheses"].items():
                        if not isinstance(hd, dict):
                            continue
                        params = hd.get("parameters") or []
                        b_crowd = [
                            f"{p['name']} ({float(p.get('boundary_mass') or 0.0):.0%})"
                            for p in params
                            if isinstance(p, dict) and (p.get("boundary_mass") or 0.0) >= 0.10
                        ][:8]
                        bad_rhat = [
                            f"{p['name']} (Rhat={'inf' if p.get('rhat_inf') else p.get('rhat')})"
                            for p in params
                            if isinstance(p, dict) and (p.get("rhat_inf") or (isinstance(p.get("rhat"), (int, float)) and float(p["rhat"]) > 1.05))
                        ][:8]
                        low_ess = [
                            f"{p['name']} (ESS={p.get('ess')})"
                            for p in params
                            if isinstance(p, dict) and isinstance(p.get("ess"), (int, float)) and float(p["ess"]) < 200.0
                        ][:8]
                        low_tess = [
                            f"{p['name']} (TailESS={p.get('tail_ess')})"
                            for p in params
                            if isinstance(p, dict) and isinstance(p.get("tail_ess"), (int, float)) and float(p["tail_ess"]) < 100.0
                        ][:8]
                        collin = [
                            f"{c.get('p1')}~{c.get('p2')} (r={c.get('r')})"
                            for c in (hd.get("collinear_pairs") or [])[:6]
                            if isinstance(c, dict)
                        ]
                        flagged_ch = sum(1 for c in (hd.get("chain_loglik_agreement") or []) if isinstance(c, dict) and c.get("flagged"))
                        rec: dict[str, Any] = {}
                        if hd.get("degenerate"):
                            rec["degenerate"] = True
                            if hd.get("stopped_reason"):
                                rec["stopped_reason"] = str(hd["stopped_reason"])
                        if hd.get("stacking_weight") is not None:
                            rec["stacking_weight"] = hd["stacking_weight"]
                        if b_crowd:
                            rec["boundary_crowded_ge_10pct"] = b_crowd
                        if bad_rhat:
                            rec["high_rhat_gt_1p05"] = bad_rhat
                        if low_ess:
                            rec["low_ess_lt_200"] = low_ess
                        if low_tess:
                            rec["low_tail_ess_lt_100"] = low_tess
                        if collin:
                            rec["collinear_pairs_ge_0p70"] = collin
                        if flagged_ch:
                            rec["flagged_chains"] = flagged_ch
                        if rec:
                            hyp_brief[str(hl)] = rec
                    if hyp_brief:
                        out["posterior_flags_by_hypothesis"] = hyp_brief
                if isinstance(cal_d, dict):
                    pt_flags: list[str] = []
                    seen_pt: set[str] = set()

                    def _collect_pt(pmap: Any) -> None:
                        if not isinstance(pmap, dict):
                            return
                        for pn, pr in pmap.items():
                            if not isinstance(pr, dict) or str(pn) in seen_pt:
                                continue
                            z_s = pr.get("z_shift")
                            z_val = abs(float(z_s)) if (isinstance(z_s, (int, float)) and not isinstance(z_s, bool) and math.isfinite(float(z_s))) else None
                            pr_m, pr_sd = pr.get("prior_mean"), pr.get("prior_sd")
                            po_m = pr.get("post_mean") if pr.get("post_mean") is not None else pr.get("post_median")
                            if (
                                isinstance(pr_m, (int, float)) and not isinstance(pr_m, bool) and math.isfinite(float(pr_m))
                                and isinstance(pr_sd, (int, float)) and not isinstance(pr_sd, bool) and math.isfinite(float(pr_sd))
                                and isinstance(po_m, (int, float)) and not isinstance(po_m, bool) and math.isfinite(float(po_m))
                            ):
                                z_calc = abs(float(po_m) - float(pr_m)) / float(pr_sd) if float(pr_sd) > 1e-12 else (999.0 if abs(float(po_m) - float(pr_m)) > 1e-12 else 0.0)
                                z_val = max(z_val, z_calc) if z_val is not None else z_calc
                            o95 = pr.get("outside_prior_95_frac")
                            o_bad = isinstance(o95, (int, float)) and not isinstance(o95, bool) and math.isfinite(float(o95)) and float(o95) > 0.50
                            if pr.get("prior_posterior_tension") is True or (z_val is not None and z_val > 2.5) or o_bad:
                                seen_pt.add(str(pn))
                                pt_flags.append(f"{pn} (z={round(z_val, 2) if z_val is not None else None}, out95={o95})")

                    ident_d = cal_d.get("identifiability") if isinstance(cal_d.get("identifiability"), dict) else {}
                    _collect_pt(ident_d.get("parameters"))
                    if isinstance(by_h := ident_d.get("by_hypothesis"), dict):
                        for hv in by_h.values():
                            if isinstance(hv, dict):
                                _collect_pt(hv.get("parameters"))
                    bi_cands: list[dict[str, Any]] = []
                    if isinstance(cal_d.get("burnin_equilibrium"), dict):
                        bi_cands.append(cal_d["burnin_equilibrium"])
                    for map_k in ("hypotheses", "models"):
                        if isinstance(hyps := cal_d.get(map_k), dict):
                            for hv in hyps.values():
                                if isinstance(hv, dict):
                                    hi = hv.get("identifiability") if isinstance(hv.get("identifiability"), dict) else {}
                                    _collect_pt(hi.get("parameters"))
                                    if isinstance(hv.get("burnin_equilibrium"), dict):
                                        bi_cands.append(hv["burnin_equilibrium"])
                    if pt_flags:
                        out["prior_posterior_tension_flags"] = pt_flags[:12]
                    for bi_d in bi_cands:
                        dr_raw = bi_d.get("burnin_stationarity_max_rel_drift")
                        dr_v = float(dr_raw) if (isinstance(dr_raw, (int, float)) and not isinstance(dr_raw, bool) and math.isfinite(float(dr_raw))) else None
                        if isinstance(pm_b := bi_d.get("per_metric"), dict):
                            for mv in pm_b.values():
                                if isinstance(mv, dict) and isinstance(mv.get("min"), (int, float)) and isinstance(mv.get("max"), (int, float)):
                                    lo_b, hi_b = float(mv["min"]), float(mv["max"])
                                    sc_b = max(abs(lo_b), abs(hi_b))
                                    if sc_b > 1e-6:
                                        rd_b = abs(hi_b - lo_b) / sc_b
                                        dr_v = max(dr_v, rd_b) if dr_v is not None else rd_b
                        if bi_d.get("passed") is False or (dr_v is not None and dr_v > 0.05) or bi_d.get("burnin_dt_matches_prod_dt") is False:
                            out["burnin_non_equilibrium"] = {
                                "max_rel_drift": round(dr_v, 6) if dr_v is not None else dr_raw,
                                "dt_matches_prod": bi_d.get("burnin_dt_matches_prod_dt"),
                            }
                            break
        except Exception:
            pass

        # 2. Hardest pre-holdout fitted streams + per-hypothesis pivotal targets (isolated; strictly allow_holdout=False)
        try:
            if _is_confined_dir(self.app_dir, out_dir):
                series_map, fit_summary = _load_fit_series(self.app_dir, allow_holdout=False)
                hard_streams = [
                    {
                        "stream": f"{r['metric']}[{r['stratum']}] ({r['split']})",
                        "n": r["n_obs"],
                        "wape": r["wape_stacked"],
                        "ci95_cov": r["ci_cov"],
                        "out_of_band": r["n_out_of_band"],
                    }
                    for r in sorted(
                        (x for x in fit_summary if x.get("wape_stacked") is not None and x.get("role_group") != "pivotal"),
                        key=lambda x: -(float(x["wape_stacked"]) + 0.5 * float(x.get("n_out_of_band") or 0) / max(1, int(x.get("n_obs") or 1))),
                    )[:6]
                ]
                if hard_streams:
                    out["hardest_pre_holdout_streams"] = hard_streams

                piv_entries: list[tuple[float, str, dict[str, Any]]] = []
                for sid, ser in sorted(series_map.items()):
                    if str(ser.get("split") or "").lower() != "pivotal_target":
                        continue
                    pts = ser.get("points") or []
                    if not pts:
                        continue
                    multi_p = len(pts) > 1
                    for pt in pts:
                        k_base = f"{ser.get('metric')}[{ser.get('stratum')}]"
                        k = f"{k_base}@{pt.get('period')}" if multi_p else k_base
                        obs_v = pt.get("obs")
                        st_v = pt.get("stacked")
                        ent: dict[str, Any] = {"observed": obs_v, "stacked": st_v}
                        if multi_p:
                            ent["period"] = pt.get("period")
                        for hk in ("h1", "h2", "h3"):
                            if pt.get(hk) is not None:
                                ent[hk] = pt.get(hk)
                        gap = abs(float(obs_v) - float(st_v)) if (obs_v is not None and st_v is not None) else -1.0
                        piv_entries.append((gap, k, ent))
                if piv_entries:
                    piv_entries.sort(key=lambda item: (-item[0], item[1]))
                    out["pivotal_targets_by_hypothesis"] = {k: ent for _, k, ent in piv_entries[:12]}
        except Exception:
            pass

        # 3. Prior repair rounds & rollback ledger (isolated residual memory across iterations)
        try:
            prior_rounds: list[dict[str, Any]] = []
            for entry in (self._repair_progress_log or [])[-6:]:
                if not isinstance(entry, dict):
                    continue
                sc = entry.get("score") if isinstance(entry.get("score"), dict) else {}
                rec_r: dict[str, Any] = {
                    "loop": str(entry.get("loop") or ""),
                    "iter": entry.get("iter"),
                    "action": str(entry.get("action") or ""),
                    "reason": str(entry.get("reason") or ""),
                }
                if sc.get("n_hard") is not None:
                    rec_r["n_hard"] = sc["n_hard"]
                if sc.get("primary_wape") is not None:
                    rec_r["primary_wape"] = sc["primary_wape"]
                if entry.get("after_open_pivotal") is not None:
                    rec_r["after_open_pivotal"] = list(entry["after_open_pivotal"])[:6]
                prior_rounds.append(rec_r)
            if prior_rounds:
                out["prior_repair_rounds"] = prior_rounds
        except Exception:
            pass
        return out

    def _write_calibration_dashboard(self, *, mid_run: bool = False) -> None:
        """Best-effort generation of standalone human-facing calibration dashboard HTML.

        When `mid_run=True`, writes to host-private `log_dir/calibration_dashboard.html` so host
        logs/decision traces are never written into the agent-writable workspace mid-stage.
        """
        try:
            from v3.calibration_dashboard import render_calibration_dashboard
            led = self._seal_mgr.load_ledger() if self.cfg.enable_holdout_seal else {"configured": False, "currently_sealed": False, "seal_status": "not_configured"}
            out_p = (self.log_dir / "calibration_dashboard.html") if mid_run else None
            render_calibration_dashboard(self.app_dir, log_dir=self.log_dir, out_path=out_p, seal_ledger=led)
        except Exception:
            pass

    def _run_policy(self, context: _RunContext, calibration: _CalibrationState, *, fresh_session: bool) -> dict[str, Any]:
        claim_meta = self._active_claim_metadata()
        policy_admitted, gate_reason = self._policy_gate_decision(
            calibration.verification, calibration.review, calibration.claims,
            claim_meta=claim_meta,
            stage2a_advisory_only=self._stage2a_status_advisory_only(calibration.verification),
        )
        self._write_host_policy_gate_artifact(policy_admitted=policy_admitted, gate_reason=gate_reason, cal_rep=calibration.verification, review=calibration.review)
        if not policy_admitted:
            self._publication_status = "blocked_calibration"
            seal_led_blk = self._seal_mgr.load_ledger()
            if self.cfg.enable_holdout_seal and seal_led_blk.get("configured"):
                try:
                    self._seal_mgr.export_audit_json()
                    (self.log_dir / "holdout_seal_ledger.json").write_text(json.dumps(seal_led_blk, indent=2), encoding="utf-8")
                except OSError:
                    pass
            self._write_calibration_dashboard()
            self._write_claim_review_files(calibration.review)
            diag_ok, diag_bytes, diag_mut, diag_audit = self._write_blocked_diagnostic_report(context, calibration, gate_reason)
            handoff.write_handoff(
                self.app_dir, verification=calibration.verification,
                publication="blocked_calibration", claim_review=calibration.review,
            )
            meta = self._flush_partial_meta(
                status="blocked_calibration", **calibration.consortium, policy_gate_reason=gate_reason, cal_verify_ok=bool(calibration.verification.get("ok")),
                cal_stop_reason=calibration.stop_reason, cal_visual_verdict=calibration.visual_verdict,
                cal_mech_verdict=calibration.mechanistic_verdict, cal_pre_policy_n_high=calibration.n_high,
                verify_ok=False, verify_hard_failures=calibration.verification.get("hard_failures") or [],
                verify_metrics=calibration.verification.get("metrics") or {}, pre_policy_claim_review=calibration.review,
                pre_policy_review_cost_usd=calibration.review_cost_usd, stage5_pub_brief_ok=False,
                stage5_pub_brief_bytes=diag_bytes, stage5_blocked_diagnostic_ok=diag_ok,
                stage5_blocked_diagnostic_mutated_files=diag_mut, blocked_diagnostic_audit=diag_audit, modeling_handoff=handoff.HANDOFF,
            )
            self._final_meta_written = True
            return meta

        self._write_calibration_dashboard()
        instruction, is_deep, budget_scale = context.instruction, context.is_deep, context.budget_scale
        s2_session, primary_claims, pre_review = calibration.session, calibration.claims, calibration.review
        pre_notice = claim_review.publication_notice(pre_review)
        claim_scope_prompt = claim_review.scope_prompt(primary_claims, claim_meta=claim_meta)

        unlock_header, holdout_notice = "", ""
        if self.cfg.enable_holdout_seal and self._seal_mgr.load_ledger().get("configured"):
            # Issue #538: Quiesce any escaped/orphaned pre-unlock stage child processes BEFORE freezing & unlocking holdout
            quiesce_res = reap_tagged_processes_detailed((self._run_proc_token,), grace_s=3.0)
            if quiesce_res.get("reaped_pids"):
                self._record_decision(
                    "pre_unlock_quiesce", "reaped_orphans",
                    reason="terminated_pre_unlock_child_processes",
                    inputs={"reaped_pids": quiesce_res["reaped_pids"]},
                )
            if not quiesce_res.get("quiesced"):
                self._record_decision(
                    "pre_unlock_quiesce", "blocked_unlock",
                    reason="pre_unlock_processes_unquiesced",
                    inputs={
                        "surviving_pids": quiesce_res.get("surviving_pids") or [],
                        "inspection_ok": bool(quiesce_res.get("inspection_ok")),
                        "signal_errors": quiesce_res.get("signal_errors") or [],
                    },
                )
                raise RuntimeError(
                    "Refusing to unlock sealed holdout while pre-unlock stage process cleanup is unconfirmed "
                    f"(surviving_pids={quiesce_res.get('surviving_pids')}, inspection_ok={quiesce_res.get('inspection_ok')})"
                )
            ul = self._seal_mgr.unlock_for_holdout()
            self._seal_active = False
            self._export_host_seal_ledger(ul)
            holdout_notice = self._seal_mgr.validation_notice(ul)
            unlock_header = (
                f"[HOST HOLDOUT UNLOCKED: Stage-2a calibration modules in `model/` and Stage-2a outputs in `output/` "
                f"(`calibration.json`, `calibration_fit.csv`, `calibration_diagnostics_timeseries.csv`, `pivotal_target_checks.json`, "
                f"`stream_metadata.json`, `posterior_diagnostics.json`, posterior files, pre-unlock predictions) "
                f"are BYTE-FROZEN & READ-ONLY (`0444`, `{str(ul.get('pre_holdout_freeze_digest') or '')[:16]}`, "
                f"{len(ul.get('pre_holdout_freeze_files') or {})} frozen model file(s)), raw `data_collected/` restored, "
                f"`output/holdout_seal_audit.json` initialized (`holdout_looks={ul.get('holdout_looks', 1)}`, `seal_status={ul.get('seal_status')}`). "
                "Score the frozen Stage-2a posterior ONCE without editing frozen calibration modules or modifying `output/calibration.json` "
                "or `output/calibration_fit.csv`; test `model/reproduce.py` only with `DMB_OUT_DIR=/tmp/repro_check`, "
                "write post-unlock holdout scoring exclusively to `output/holdout_eval.json` and `output/holdout_fit.csv` "
                "(any descriptive keys allowed — zero key restrictions), and place Stage-2b code under downstream driver names "
                "(`score_holdout.py`, `policy.py`, `figures.py`, `reproduce.py`, `sensitivity.py`, `cea.py`, `stage2b_*.py`, `bibliography.py`).]\n\n"
            )

        s2b_prompt = (
            unlock_header + STAGE2B_PROMPT + (DEEP_STAGE2B_ADDENDUM if is_deep else "")
            + context.cloud_addendum + self._format_intervention_contract_note()
        )
        cal_m = calibration.verification.get("metrics") if isinstance(calibration.verification.get("metrics"), dict) else {}
        cav_lines: list[str] = []
        if cal_m.get("posterior_rhat_borderline"):
            cav_lines.append(f"- **Borderline MCMC mixing (`R-hat={cal_m.get('posterior_rhat')}` > 1.05, <= 1.20):** Explicitly disclose this convergence caveat in Credibility Scope.")
        if gate_reason == "admitted_conv_ess_caveat":
            cav_lines.append("- **Soft ESS diagnostic caveat (`policy_gate_reason=admitted_conv_ess_caveat`):** Primary calibration WAPE cleared `<= 0.25`, so fold/synthetic-recovery `CONV_ESS` was downgraded to a soft caveat; disclose exact ESS bounds transparently in `output/report.md`.")
        s2a_adv_p = self._stage2a_status_advisory_only(calibration.verification)
        _, _, s2a_soft_cavs = self._deterministic_cal_ok(
            calibration.verification, primary_claims, stage2a_advisory_only=s2a_adv_p,
        )
        if (gate_reason == "admitted_stage2a_caveat" or "stage2a_status_not_ready" in s2a_soft_cavs) and s2a_adv_p is not False:
            cav_lines.append(
                "- **Host Scoped Admission (`scoped_exploratory_override=True`, `policy_gate_reason="
                f"{gate_reason}`):** All deterministic host convergence, physics, and fit gates passed; "
                "`stage2a_status.ready_for_policy_runs=False` reflects only advisory memo notes. Disclose the "
                "specific advisory caveat transparently in `output/report.md`, and DO NOT stamp the entire "
                "Stage-2b report `EXPLORATORY_UNCERTIFIED` or withhold clean `high_confidence`/`directional_conditional` "
                "policy claims solely on that advisory flag."
            )
        if cav_lines:
            s2b_prompt += "\n\n## Mandatory Pre-Policy Diagnostic Caveats to Disclose\n" + "\n".join(cav_lines) + "\n"
        if holdout_notice:
            s2b_prompt += "\n\n" + holdout_notice
        if pre_notice:
            ev_ids = [str(x) for x in (pre_review.get("evidence_limited_ids") or []) if x]
            ev_note = f" Specifically, address ALL evidence-limited finding IDs `{', '.join(ev_ids)}`." if ev_ids else ""
            s2b_prompt += (
                "\nThe harness triaged these claims into 3 tiers (`high_confidence`, `directional_conditional`, `exploratory_withheld`):\n"
                "- **Insufficient fit (`exploratory_withheld`)**: quarantine its numbers strictly as exploratory and do NOT recommend a policy from it.\n"
                "- **Directional finding only / Directional conditional (`directional_conditional`)**: directional conclusion holds across hypotheses/sensitivity bounds; issue the directional recommendation clearly while explicitly caveating exact point-estimate/ICER magnitude.\n"
                f"- **Evidence-limited**: run a sensitivity/mechanism-fork envelope, report decision-flip thresholds, and state value of information.{ev_note}\n"
                "- Deliver full policy analysis for all `high_confidence` and `directional_conditional` claims.\n\n" + pre_notice
            )
        if calibration.timed_out:
            s2b_prompt = "IMPORTANT RUNTIME GUARD & CONTINUATION HANDOFF: Stage-2a.5 repair TIMED OUT mid-flight. Inspect existing `model/` edits and verify `output/calibration.json` before policy runs.\n\n" + s2b_prompt
        if fresh_session:
            s2_session = f"{s2_session}_policy"
        s2b_res = self._call_builder(
            "stage2b_policy_report", self._checkpoint_prompt(context, calibration.verification, s2b_prompt) if fresh_session else s2b_prompt,
            resume=not fresh_session, budget=self._builder_cap(28.0, budget_scale, min_headroom=8.0), session_id=s2_session, effort="medium",
        )

        # Stage 3: Full Deterministic Exit Verifier + Diminishing-Returns Ratchet Repairs
        vrep = self._run_verify(stage="full")
        prev_v3_timed_out = bool(s2b_res.get("timed_out"))
        v3_best_snap, v3_best_score = self.state_dir / "v3_best_snapshot", self._score_workspace_state(vrep)
        v3_best_seal_digests = (
            list(self._seal_mgr.load_ledger().get("seen_post_unlock_frozen_digests") or [])
            if self.cfg.enable_holdout_seal
            else None
        )
        verify_stop_reason = "verified_ok" if vrep.get("ok") else "not_run"
        if not vrep.get("ok"):
            self._save_snapshot(target_dir=v3_best_snap)
        for rep_i in range(1, max(0, int(self.cfg.max_verify_repairs)) + 1):
            if vrep.get("ok"):
                verify_stop_reason = "verified_ok"
                break
            if (rem_r := self._remaining_run_s()) is not None and rem_r < 480:
                verify_stop_reason = "run_deadline_reserve"
                break
            v3_prompt = STAGE3_REPAIR_PROMPT.format(verify_json=json.dumps(vrep, indent=2))
            if prev_v3_timed_out:
                v3_prompt = "IMPORTANT CONTINUATION HANDOFF: Your previous Stage-2b/Stage-3 pass stopped mid-flight after editing files. Inspect existing edits first and run `model/reproduce.py` cleanly.\n\n" + v3_prompt
            v3_res = self._call_builder(f"stage3_verify_repair_{rep_i}", v3_prompt, resume=True, budget=self._builder_cap(30.0 + 3.0 * rep_i, budget_scale, min_headroom=5.0), session_id=s2_session, effort="medium")
            prev_v3_timed_out = bool(v3_res.get("timed_out"))
            vrep = self._run_verify(stage="full")
            should_stop, v3_best_score, vrep, verify_stop_reason = self._evaluate_ratchet_step(
                "stage3_verify", rep_i, v3_best_score, v3_best_snap, vrep, v3_res, "full",
                record_trace=True, pre_seal_digests=v3_best_seal_digests,
            )
            if (
                not should_stop
                and verify_stop_reason == "max_repairs_reached"
                and self.cfg.enable_holdout_seal
            ):
                # Advance digest baseline ONLY when an improved snapshot replaced v3_best_snap (never after timeout handoffs!)
                v3_best_seal_digests = list(self._seal_mgr.load_ledger().get("seen_post_unlock_frozen_digests") or [])
            if should_stop:
                break
        if vrep.get("ok") or self._can_publish_with_caveats(vrep):
            self._save_snapshot()

        # Stage 4a: 3-Way Parallel Cross-Family Specialist Auditors
        ledger_p = self.state_dir / "v3_study_ledger.json"
        write_study_ledger(self.app_dir, ledger_p)
        all_imgs, vjson = self._find_output_pngs(cal_only=False), json.dumps(vrep, indent=2)
        locked_dc_4a = self._locked_contract_path()
        locked_ic_4a = self._locked_intervention_contract_path()
        policy_levers = extract_contract_policy_levers(
            self.app_dir,
            contract_path=locked_dc_4a if locked_dc_4a.is_file() else None,
            intervention_contract_path=locked_ic_4a if locked_ic_4a.is_file() else None,
        )
        has_policy_levers = len(policy_levers) >= 1
        multi_lever = len(policy_levers) > 3
        math_prompt = SPEC_MATH_PROMPT.format(
            instruction=instruction, verify_json=vjson, ledger_path=str(ledger_p),
        )
        if has_policy_levers:
            cap_note = (
                f"Because `decision_contract.yaml` defines >3 active policy levers ({', '.join(policy_levers)}), "
                "audit EVERY lever thoroughly without stopping at a fixed finding cap: "
                if multi_lever
                else f"Active policy lever(s) declared ({', '.join(policy_levers)}): "
            )
            math_prompt += (
                f"\n\n## Per-Lever Denominator, Free-Rider & Cost-Billing Audit ({len(policy_levers)} levers detected)\n"
                + cap_note
                + "check EVERY unblocked lever for post-freeze bolt-ons, unbilled-stock free-rider hazard modifiers on pre-existing compartments, "
                "`treated_flow` vs. `billed_flow` & `cost_lines()` parity (no double-multiplied sensitivity/coverage), and false-positive costs on "
                "`specificity < 1.0` levers. Tag each lever-specific defect with `\"lever_id\"`, and include a top-level "
                '`"lever_audit_status": {"<lever_id>": {"status": "audited_ok" | "defect_found" | "blocked", '
                '"ode_effect_loc": "<file.py:line>", "cost_billing_loc": "<file.py:line>", "denominator_note": "<1-line check>"}}` '
                "key covering EVERY declared lever with concrete `file:line` receipts for BOTH the ODE transition and the billing formula.\n"
            )
        s4a_specs = (
            ("math", "stage4a_critic_math", math_prompt, [], "_math"),
            ("visual_cal", "stage4a_critic_visual_cal", SPEC_VISUAL_CAL_PROMPT.format(instruction=instruction, verify_json=vjson, ledger_path=str(ledger_p)), all_imgs, "_vis"),
            ("policy_prose", "stage4a_critic_policy_prose", SPEC_POLICY_PROSE_PROMPT.format(instruction=instruction, verify_json=vjson), [], "_pol"),
        )
        if (rem_4a := self._remaining_run_s()) is not None and rem_4a <= 60:
            spec_objs = {k: {"verdict": "ERROR", "summary": f"Skipped Stage 4a specialist '{k}' (run deadline reserve: {int(rem_4a)}s remaining).", "critical_issues": []} for k in ("math", "visual_cal", "policy_prose")}
        else:
            guard_snap_4a = self.state_dir / "critic_guard_snapshot"
            self._save_snapshot(target_dir=guard_snap_4a)
            with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:
                futs = {k: ex.submit(self._call_critic, tag, pr + claim_scope_prompt, images=imgs, home_suffix=suf) for k, tag, pr, imgs, suf in s4a_specs}
                s4a_res_map = {k: fut.result() for k, fut in futs.items()}
            if self._handle_critic_mutations([(f"stage4a_critic_{k}", r) for k, r in s4a_res_map.items()], stage_label="stage4a", restore_from_snapshot=False):
                self._restore_snapshot(source_dir=guard_snap_4a, exact=True)
                vrep = self._run_verify(stage="full")
            spec_objs = {k: _parse_critic_verdict(s4a_res_map[k], k) for k in ("math", "visual_cal", "policy_prose")}
        if (rem_r := self._remaining_run_s()) is None or rem_r > 360:
            for skey, stag, sprompt, simgs, ssuf in s4a_specs:
                if str(spec_objs[skey].get("verdict") or "").upper() == "ERROR":
                    r_res, r_mut, _ = self._run_guarded_critic(f"{stag}_retry", sprompt + claim_scope_prompt, stage_label="stage4a_retry", images=simgs, home_suffix=f"{ssuf}_r")
                    if r_mut:
                        vrep = self._run_verify(stage="full")
                    r_obj = _parse_critic_verdict(r_res, skey)
                    if str(r_obj.get("verdict") or "").upper() != "ERROR":
                        spec_objs[skey] = r_obj

        lever_audit: dict[str, dict[str, Any]] = {}
        unaudited_levers: list[str] = []
        if has_policy_levers and str(spec_objs["math"].get("verdict") or "").upper() != "ERROR":
            lever_audit = build_per_lever_audit_summary(
                policy_levers, spec_objs["math"], app_dir=self.app_dir, require_loc_receipts=True,
            )
            unaudited_levers = [lv for lv, rec in lever_audit.items() if rec.get("status") == "unaudited"]
            if unaudited_levers and ((rem_lr := self._remaining_run_s()) is None or rem_lr > 360):
                unaud_details = "; ".join(
                    f"{lv}: {lever_audit[lv].get('denominator_note') or 'unaudited'}"
                    for lv in unaudited_levers
                )
                retry_prompt = (
                    math_prompt
                    + f"\n\n## Targeted Lever-Audit Completion Retry\n"
                    f"Your previous response left {len(unaudited_levers)} declared lever(s) unaudited, malformed, or missing valid Python `model/*.py:line` receipts: "
                    f"{unaud_details}.\n"
                    "Inspect ONLY these missing levers in `model/*.py`, `output/sensitivity.json`, and the ledger, "
                    "and return valid JSON containing `verdict`, `summary`, any `critical_issues` (with `lever_id`), "
                    "and `lever_audit_status` mapping EVERY missing lever to "
                    '`{"status": "audited_ok" | "defect_found" | "blocked", "ode_effect_loc": "<model/file.py:line>", "cost_billing_loc": "<model/file.py:line>", "denominator_note": "<1-line check>"}`.'
                )
                lr_res, lr_mut, _ = self._run_guarded_critic(
                    "stage4a_critic_math_lever_retry", retry_prompt + claim_scope_prompt,
                    stage_label="stage4a_lever_retry", images=[], home_suffix="_math_lr",
                )
                if lr_mut:
                    vrep = self._run_verify(stage="full")
                    lr_obj = {"verdict": "ERROR", "summary": "Stage 4a lever-audit retry mutated protected workspace artifacts.", "critical_issues": []}
                else:
                    lr_obj = _parse_critic_verdict(lr_res, "math")
                if str(lr_obj.get("verdict") or "").upper() != "ERROR":
                    from v3.snapshots import _clean_lever_id as _clean_lv_id
                    cur_lmap = dict(spec_objs["math"].get("lever_audit_status") or {}) if isinstance(spec_objs["math"].get("lever_audit_status"), dict) else {}
                    unaud_norm = {_norm_lever_key(u) for u in unaudited_levers}
                    if isinstance(lr_obj.get("lever_audit_status"), dict):
                        for rk, rv in lr_obj["lever_audit_status"].items():
                            rk_norms = {_norm_lever_key(rk), _norm_lever_key(_clean_lv_id(rk))}
                            matched_norms = rk_norms & unaud_norm
                            if matched_norms:
                                # Evict any stale Round-1 key for the same lever so retry receipts are never shadowed
                                for old_k in list(cur_lmap.keys()):
                                    if {_norm_lever_key(old_k), _norm_lever_key(_clean_lv_id(old_k))} & matched_norms:
                                        cur_lmap.pop(old_k, None)
                                cur_lmap[rk] = rv
                    spec_objs["math"]["lever_audit_status"] = cur_lmap
                    if isinstance(lr_obj.get("critical_issues"), list) and lr_obj["critical_issues"]:
                        spec_objs["math"]["critical_issues"] = list(spec_objs["math"].get("critical_issues") or []) + list(lr_obj["critical_issues"])
                    if str(lr_obj.get("verdict") or "").upper() == "REVISE":
                        spec_objs["math"]["verdict"] = "REVISE"
                    lever_audit = build_per_lever_audit_summary(
                        policy_levers, spec_objs["math"], app_dir=self.app_dir, require_loc_receipts=True,
                    )
                    unaudited_levers = [lv for lv, rec in lever_audit.items() if rec.get("status") == "unaudited"]

            # Convert any explicit defect_found in lever_audit_status into an actionable HIGH issue BEFORE verdict/merge
            math_issues = list(spec_objs["math"].get("critical_issues") or [])
            high_math_issues = [it for it in math_issues if isinstance(it, dict) and str(it.get("severity") or "HIGH").upper() == "HIGH"]
            synth_added = 0
            for idx_lv, (lv, rec) in enumerate(lever_audit.items(), 1):
                if rec.get("status") != "defect_found":
                    continue
                if any(_issue_targets_lever(it, lv, _norm_lever_key(lv)) for it in high_math_issues):
                    continue
                synth_added += 1
                note = rec.get("denominator_note") or "treated-vs-billed denominator or frozen-engine defect reported"
                syn_lv = {
                    "id": f"M-LEVER-{idx_lv:02d}",
                    "severity": "HIGH",
                    "axis": "math_sampler",
                    "lever_id": lv,
                    "claim": f"Lever '{lv}' denominator/pool alignment defect: {note}",
                    "evidence": f"stage4a_critic_math:lever_audit_status[{lv}]",
                    "fix": f"Fix treated_flow vs billed_flow / frozen-engine attribution for lever '{lv}' and re-run model/reproduce.py",
                }
                math_issues.append(syn_lv)
                high_math_issues.append(syn_lv)
            if synth_added:
                spec_objs["math"]["critical_issues"] = math_issues
                spec_objs["math"]["verdict"] = "REVISE"
            elif any(rec.get("status") == "defect_found" for rec in lever_audit.values()):
                spec_objs["math"]["verdict"] = "REVISE"

        # v4.8.0 (A4): Preserve ALL genuine specialist HIGH defects instead of truncating at 1-2 per specialist
        high_issues, med_chart_issues = merge_specialist_issues(
            spec_objs,
            caps_high=(("math", 20), ("visual_cal", 10), ("policy_prose", 15)),
            max_total_high=45,
            max_total_med=6,
        )
        merged_issues = high_issues + med_chart_issues
        any_revise = any(str(spec_objs[k].get("verdict") or "").upper() == "REVISE" for k in spec_objs)
        any_error = any(str(spec_objs[k].get("verdict") or "").upper() == "ERROR" for k in spec_objs)
        if any_revise and not merged_issues:
            for k in ("math", "visual_cal", "policy_prose"):
                if str(spec_objs[k].get("verdict") or "").upper() == "REVISE":
                    syn = {"id": f"{k.upper()}-01", "severity": "HIGH", "specialist": k, "claim": str(spec_objs[k].get("summary") or f"{k} specialist requested revision")[:240], "evidence": f"stage4a_critic_{k}", "fix": "Address specialist revision summary and re-run model/reproduce.py"}
                    high_issues.append(syn)
                    merged_issues.append(syn)
        crit_obj: dict[str, Any] = {
            "verdict": "REVISE" if any_revise else ("ERROR" if any_error else "PASS"),
            "summary": " | ".join(f"{k}: {spec_objs[k].get('summary', '')}" for k in ("math", "visual_cal", "policy_prose")),
            "specialist_verdicts": {k: spec_objs[k].get("verdict") for k in spec_objs},
            "critical_issues": merged_issues, "raw_specialists": spec_objs,
        }
        if has_policy_levers:
            crit_obj["per_lever_denominator_audit"] = lever_audit or build_per_lever_audit_summary(
                policy_levers, spec_objs.get("math") or {}, app_dir=self.app_dir, require_loc_receipts=True,
            )
        (self.app_dir / "cross_model_critique.json").write_text(json.dumps(crit_obj, indent=2), encoding="utf-8")

        signoff_obj: dict[str, Any] = {"verdict": "SKIPPED", "critical_issues": []}
        signoff_hashes: dict[str, str] = {}
        so_mut = False
        ran_stage4b_sync = False
        if crit_obj["verdict"] == "REVISE" and merged_issues:
            # v4.8.3 (#574): Deduplicate & impact-prioritize Stage 4a HIGH findings before repair and sign-off
            # so stage4a_critic_repair fixes the highest-impact unique defects cleanly instead of drowning in duplicates.
            raw_s4a_high = [
                f for src, rev in spec_objs.items() for f in claim_review.high_findings(src, rev)
            ]
            dedup_s4a_high = claim_review.deduplicate_findings(raw_s4a_high)
            _s4a_imp_ord = {"pivotal_direction": 0, "pivotal": 1, "pivotal_magnitude": 2, "unspecified": 3, "non_pivotal": 4}
            dedup_s4a_high.sort(key=lambda f: (
                _s4a_imp_ord.get(str(f.get("decision_impact") or "unspecified").strip().lower(), 3),
                str(f.get("review_id") or ""),
            ))
            s4a_review_findings = [
                {
                    "review_id": f["review_id"],
                    "claim": f.get("claim"),
                    **({"fix": f.get("fix") or f.get("repair")} if (f.get("fix") or f.get("repair")) else {}),
                    **({"merged_from_ids": f["merged_from_ids"]} if f.get("merged_from_ids") else {}),
                    **({"merged_claims": f["merged_claims"]} if f.get("merged_claims") else {}),
                    **({"merged_fixes": f["merged_fixes"]} if f.get("merged_fixes") else {}),
                    **({"has_distinct_merged_defects": True} if f.get("has_distinct_merged_defects") else {}),
                }
                for f in dedup_s4a_high
            ]
            prioritized_issues = dedup_s4a_high + med_chart_issues if dedup_s4a_high else merged_issues
            repair_payload: dict[str, Any] = {"summary": crit_obj.get("summary"), "critical_issues": prioritized_issues}
            if s4a_review_findings:
                repair_payload["review_findings"] = s4a_review_findings
            if has_policy_levers and crit_obj.get("per_lever_denominator_audit"):
                repair_payload["per_lever_denominator_audit"] = crit_obj["per_lever_denominator_audit"]
            s4a_session = f"{s2_session}_s4a_repair"
            s4a_res = self._call_builder(
                "stage4a_critic_repair",
                "Inspect the workspace files (`model/`, `output/`, `decision_contract.yaml`) on disk and execute these targeted specialist repairs cleanly.\n\n"
                + STAGE4_REPAIR_PROMPT.format(critique_json=json.dumps(repair_payload, indent=2)),
                resume=False, budget=self._builder_cap(38.0, budget_scale, min_headroom=6.0), session_id=s4a_session, effort="medium",
            )
            vrep = self._run_verify_fix_and_commit("stage4a_post_repair_verify_fix", self._run_verify(stage="full"), s4a_session, 41.0, budget_scale, 4.0, timed_out_handoff=bool(s4a_res.get("timed_out")))
            so_res, so_mut, signoff_hashes = self._run_guarded_critic(
                "stage4b_critic_signoff",
                CRITIC_SIGNOFF_PROMPT.format(prior_critique_json=json.dumps(repair_payload, indent=2), verify_json=json.dumps(vrep, indent=2)) + claim_scope_prompt,
                stage_label="stage4b", images=self._find_output_pngs(cal_only=False)[:4], budget=2.0, home_suffix="_signoff",
            )
            if so_mut:
                vrep = self._run_verify(stage="full")
                signoff_hashes = {}
            signoff_obj = {"verdict": "ERROR", "summary": "Stage 4b sign-off critic mutated protected workspace artifacts.", "critical_issues": []} if so_mut else _parse_critic_verdict(so_res, "signoff")
            (self.app_dir / "cross_model_signoff.json").write_text(json.dumps(signoff_obj, indent=2), encoding="utf-8")
            so_high = [it for it in (signoff_obj.get("critical_issues") or []) if isinstance(it, dict) and str(it.get("severity") or "HIGH").upper() == "HIGH"]
            if str(signoff_obj.get("verdict") or "").upper() == "REVISE" and so_high:
                self._call_builder("stage4b_sync_fix", STAGE4B_SYNC_PROMPT.format(signoff_json=json.dumps({"summary": signoff_obj.get("summary"), "critical_issues": so_high}, indent=2)), resume=True, budget=self._builder_cap(44.0, budget_scale, min_headroom=4.0), session_id=s4a_session, effort="medium", disallowed_tools=("Agent",))
                vrep = self._run_verify_fix_and_commit("stage4b_post_sync_verify_fix", self._run_verify(stage="full"), s4a_session, 46.0, budget_scale, 3.0)
                ran_stage4b_sync = True

        current_hashes = self._hash_locked_files(include_publication=True)
        resolved_pre, ev_limited_pre, unresolved_pre = [], [], []
        for item in (pre_review.get("findings") or []):
            if not isinstance(item, dict):
                continue
            art = item.get("recheck_artifact") if isinstance(item.get("recheck_artifact"), dict) else None
            art_ok = bool(art and isinstance(art.get("path"), str) and isinstance(art.get("sha256"), str) and current_hashes.get(art["path"]) == art["sha256"])
            st_pre = str(item.get("status") or "open").strip().lower()
            if st_pre == "resolved" and art_ok:
                resolved_pre.append(item)
            elif st_pre == "evidence_limited" and (not art or art_ok):
                # Preserve verified pre-policy evidence_limited caveats directly without re-queuing as open_pivotal_fixable
                ev_limited_pre.append(item)
            else:
                unresolved_pre.append(item)
        raw_final_findings = unresolved_pre + [f for src, rev in (*spec_objs.items(), ("signoff", signoff_obj)) for f in claim_review.high_findings(src, rev)]
        findings = claim_review.deduplicate_findings(raw_final_findings)
        for skey, sobj in spec_objs.items():
            if str(sobj.get("verdict") or "").upper() == "ERROR":
                findings.append({"review_id": f"stage4a_critic_{skey}:error", "review_source": f"stage4a_critic_{skey}", "severity": "HIGH", "claim": f"Mandatory Stage 4a specialist critic '{skey}' unavailable (ERROR); final audit incomplete.", "scope_known": False, "decision_impact": "non_pivotal", "root_cause": "review_unavailable"})
        if has_policy_levers and unaudited_levers:
            findings.append({
                "review_id": "stage4a_critic_math:unaudited_levers",
                "review_source": "stage4a_critic_math",
                "severity": "HIGH",
                "claim": f"Stage 4a math critic left {len(unaudited_levers)} declared active policy lever(s) unaudited or missing file:line receipts ({', '.join(unaudited_levers)}); per-lever denominator audit incomplete.",
                "scope_known": False,
                "decision_impact": "non_pivotal",
                "root_cause": "review_unavailable",
            })
        _, _, cal_soft_cavs = self._deterministic_cal_ok(
            calibration.verification, primary_claims,
            stage2a_advisory_only=self._stage2a_status_advisory_only(calibration.verification),
        )
        merged_final_findings = list(findings)
        seen_fids = {f.get("review_id") for f in merged_final_findings if isinstance(f, dict)}
        for pf in claim_review.pivotal_target_findings(vrep):
            if pf["review_id"] not in seen_fids:
                merged_final_findings.append(pf)
                seen_fids.add(pf["review_id"])
        so_assess = signoff_obj.get("assessments") if isinstance(signoff_obj.get("assessments"), list) else []
        so_by_id = {
            str(a.get("review_id") or "").strip(): a
            for a in so_assess
            if isinstance(a, dict) and str(a.get("review_id") or "").strip()
        }

        def _signoff_covers_finding(f_item: dict[str, Any]) -> bool:
            cid = str(f_item.get("review_id") or "").strip()
            m_ids = [str(aid).strip() for aid in (f_item.get("merged_from_ids") or []) if str(aid or "").strip()]
            if f_item.get("has_distinct_merged_defects") and m_ids:
                return cid in so_by_id and all(aid in so_by_id for aid in m_ids)
            return cid in so_by_id or (bool(m_ids) and all(aid in so_by_id for aid in m_ids))

        all_findings_covered = bool(
            merged_final_findings
            and all(_signoff_covers_finding(f) for f in merged_final_findings)
            and all(
                (a.get("status") != "resolved")
                or (isinstance(a.get("artifact"), str) and bool(signoff_hashes.get(a["artifact"])))
                for a in so_by_id.values()
            )
        )
        can_reuse_signoff_recheck = bool(
            str(signoff_obj.get("verdict") or "").upper() == "PASS"
            and not so_mut
            and not ran_stage4b_sync
            and not unresolved_pre
            and not any_error
            and not unaudited_levers
            and bool(signoff_hashes)
            and all_findings_covered
        )
        if can_reuse_signoff_recheck:
            _, _, cur_soft_cavs = self._deterministic_cal_ok(
                vrep, primary_claims,
                stage2a_advisory_only=self._stage2a_status_advisory_only(vrep),
            )
            det_eff_ok = bool(vrep.get("ok") or self._can_publish_with_caveats(vrep))
            merged_cavs = list(dict.fromkeys(list(cal_soft_cavs) + list(cur_soft_cavs)))
            review = claim_review.assess_claims(
                primary_claims, merged_final_findings, {"verdict": "PASS", "assessments": so_assess},
                source="stage4b_critic_signoff_merged",
                artifact_hashes=signoff_hashes,
                verification=vrep, claim_meta=claim_meta,
                fork_invariance=self._extract_fork_invariance(vrep, primary_claims) or None,
                deterministic_calibration_ok=det_eff_ok, soft_caveats=merged_cavs or None,
                pre_verified_evidence_limited=ev_limited_pre or None,
            )
            self._record_decision(
                "stage4b_finding_recheck", "skip_merged_with_signoff",
                reason="signoff_pass_with_verified_assessments",
                inputs={"n_findings": len(merged_final_findings), "n_assessments": len(so_assess)},
            )
        else:
            review, vrep = self._recheck_findings(
                "stage4b_finding_recheck", "final model and policy", primary_claims, findings, vrep, stage="full",
                post_sync_fix=ran_stage4b_sync,
                prior_soft_caveats=cal_soft_cavs,
                pre_verified_evidence_limited=ev_limited_pre or None,
            )
        if resolved_pre:
            review["findings"] = resolved_pre + list(review.get("findings") or [])
        self._write_claim_review_files(review)
        self._sync_claim_review_to_answer_json(review)
        review_notice = claim_review.publication_notice(review) + self._seal_mgr.validation_notice(self._seal_mgr.load_ledger())

        critic_review_complete = bool(
            not any_error
            and not unaudited_levers
            and str(crit_obj.get("verdict") or "").upper() != "ERROR"
            and str(signoff_obj.get("verdict") or "").upper() != "ERROR"
        )
        vrep, publication = self._publish(context, s2_session, vrep, review_notice, critic_review_complete, review=review)
        seal_led_final = self._seal_mgr.load_ledger()
        if self.cfg.enable_holdout_seal and seal_led_final.get("configured"):
            try:
                (self.log_dir / "holdout_seal_ledger.json").write_text(json.dumps(seal_led_final, indent=2), encoding="utf-8")
            except OSError:
                pass
        meta = self._flush_partial_meta(
            status="completed", **calibration.consortium, compute=context.comp_st,
            idle_timeout_s=self.cfg.idle_timeout_s, run_deadline_s=self.cfg.run_deadline_s,
            policy_gate_reason=gate_reason, cal_verify_ok=bool(calibration.verification.get("ok")),
            cal_stop_reason=calibration.stop_reason, cal_visual_verdict=calibration.visual_verdict,
            cal_mech_verdict=calibration.mechanistic_verdict, cal_pre_policy_n_high=calibration.n_high,
            pre_policy_claim_review=pre_review, pre_policy_review_cost_usd=calibration.review_cost_usd,
            verify_ok=bool(vrep.get("ok")), verify_stop_reason=verify_stop_reason,
            verify_hard_failures=vrep.get("hard_failures") or [], verify_metrics=vrep.get("metrics") or {},
            critic_verdict=crit_obj.get("verdict"), critic_review_complete=critic_review_complete,
            critic_n_high=len(high_issues), critic_n_med_chart=len(med_chart_issues),
            critic_specialists=crit_obj.get("specialist_verdicts"), signoff_verdict=signoff_obj.get("verdict"),
            signoff_n_high=len(signoff_obj.get("critical_issues") or []), claim_review=review, **publication,
        )
        self._final_meta_written = True
        return meta

    def _write_blocked_diagnostic_report(
        self, context: _RunContext, calibration: _CalibrationState, gate_reason: str,
    ) -> tuple[bool, int, list[str], dict[str, Any]]:
        """Write a strictly SHA-256-locked Blocked Diagnostic & Abstention Report keeping holdout sealed."""
        if (rem := self._remaining_run_s()) is not None and rem < 120:
            return False, 0, [], {}
        allowed = {
            "output/report.md", "output/publication_brief.md", "output/governance_appendix.md",
            "output/bibliography.json", "output/answer.json", "output/claim_provenance.json",
        }
        ms_p = self.app_dir / "output" / "model_spec.yaml"
        if not ms_p.exists() and not ms_p.is_symlink():
            allowed.add("output/model_spec.yaml")
        diag_snap = self.state_dir / "blocked_diag_snapshot"
        self._save_snapshot(target_dir=diag_snap)
        pre_hashes = {k: v for k, v in self._hash_locked_files().items() if k not in allowed}
        seal_led = self._seal_mgr.load_ledger()
        seal_status, holdout_looks = str(seal_led.get("seal_status") or "not_configured"), int(seal_led.get("holdout_looks") or 0)
        spec_summary: dict[str, Any] = dict(calibration.review) if isinstance(calibration.review, dict) else {}
        spec_summary.setdefault("status", "blocked_calibration")
        spec_summary["calibration_blocked"] = True
        spec_summary["study_admission"] = "block"
        spec_summary["policy_gate_reason"] = gate_reason
        if not spec_summary.get("claims") and calibration.claims:
            c_meta = self._active_claim_metadata()
            spec_summary["claims"] = {
                cid: {
                    "statement": stmt,
                    "status": "calibration_blocked",
                    **({"claim_type": (c_meta.get(cid) or {}).get("claim_type")} if (c_meta.get(cid) or {}).get("claim_type") else {}),
                }
                for cid, stmt in calibration.claims.items()
            }
        review_notice = claim_review.publication_notice(spec_summary) + self._seal_mgr.validation_notice(seal_led)
        v_summary = {
            "ok": bool(calibration.verification.get("ok")), "hard_failures": (calibration.verification.get("hard_failures") or [])[:20],
            "warnings": (calibration.verification.get("warnings") or [])[:20],
            "pivotal_target_results": (calibration.verification.get("metrics") or {}).get("pivotal_target_results") or [],
        }
        self._call_builder(
            "stage5_blocked_diagnostic_report",
            "Read the existing sealed workspace files (`decision_contract.yaml`, `data_collected/data_forensics.md`, `output/calibration.json`, `output/calibration_fit.csv`, `output/pivotal_target_checks.json`, `output/policy_gate.json`) from disk and write the blocked diagnostic deliverables cleanly.\n\n"
            + STAGE5_BLOCKED_DIAGNOSTIC_PROMPT.format(gate_reason=gate_reason, seal_status=seal_status, holdout_looks=holdout_looks, verify_json=json.dumps(v_summary, indent=2), review_notice=review_notice or "(No additional specialist notice.)"),
            resume=False, budget=self._builder_cap(32.0, context.budget_scale, min_headroom=3.0),
            session_id=f"{calibration.session}_blocked_diag", effort="medium", disallowed_tools=("Agent",),
        )
        post_hashes = {k: v for k, v in self._hash_locked_files().items() if k not in allowed}
        mutated = sorted(k for k in set(pre_hashes) | set(post_hashes) if pre_hashes.get(k) != post_hashes.get(k))
        pub_p, rep_p, ans_p = self.app_dir / "output" / "publication_brief.md", self.app_dir / "output" / "report.md", self.app_dir / "output" / "answer.json"
        if mutated:
            self._restore_snapshot(source_dir=diag_snap, exact=True)
            for p in (pub_p, rep_p):
                if p.is_file() and not p.is_symlink():
                    p.unlink(missing_ok=True)
            return False, 0, mutated, {}

        seal_note = "the holdout remains physically sealed (`seal_status=sealed`, `holdout_looks=0`)" if (seal_status == "sealed" and holdout_looks == 0) else f"authoritative holdout ledger state is `seal_status={seal_status}`, `holdout_looks={holdout_looks}`"
        banner = f"# STATUS: BLOCKED — CALIBRATION GATE NOT PASSED (DO NOT USE FOR POLICY DECISION)\n\n> **Host Gate Verdict:** `status=blocked_calibration` (`policy_gate_reason={gate_reason}`). Stage 2b policy counterfactuals were withheld; {seal_note}.\n\n"
        for doc_p in (pub_p, rep_p):
            if doc_p.is_file() and not doc_p.is_symlink() and not doc_p.parent.is_symlink():
                try:
                    body = doc_p.read_text(encoding="utf-8", errors="replace")
                    has_blocked_hdr = "BLOCKED" in body[:300].upper()
                    need_notice = bool(review_notice and review_notice.strip() not in body)
                    if not has_blocked_hdr:
                        doc_p.write_text(banner + (review_notice if need_notice else "") + body, encoding="utf-8")
                    elif need_notice:
                        doc_p.write_text(body.rstrip() + "\n\n" + review_notice, encoding="utf-8")
                except OSError:
                    pass
        if ans_p.is_file() and not ans_p.is_symlink() and not ans_p.parent.is_symlink():
            try:
                if isinstance(ans_obj := json.loads(ans_p.read_text(encoding="utf-8")), dict):
                    ans_obj.update({"decision_readiness": "blocked_calibration", "policy_gate_reason": gate_reason, "policy_recommendation": None, "seal_status": seal_status, "holdout_looks": holdout_looks})
                    ans_p.write_text(json.dumps(ans_obj, indent=2), encoding="utf-8")
            except Exception:
                pass

        gov_p = self.app_dir / "output" / "governance_appendix.md"
        if not gov_p.is_symlink() and not gov_p.parent.is_symlink():
            try:
                holdout_meta: dict[str, Any] = {
                    "seal_status": seal_status,
                    "holdout_looks": holdout_looks,
                    "policy_gate_reason": gate_reason,
                }
                if seal_led.get("pre_unlock_seal_status"):
                    holdout_meta["pre_unlock_seal_status"] = seal_led["pre_unlock_seal_status"]
                if seal_led.get("n_rows_stripped") is not None:
                    holdout_meta["n_rows_stripped"] = seal_led["n_rows_stripped"]
                repro_meta = {
                    "ok": bool(calibration.verification.get("ok")),
                    "status": "blocked_calibration",
                    "policy_gate_reason": gate_reason,
                    "hard_codes": list(calibration.verification.get("hard_codes") or []),
                }
                gov_md = brief_format.build_governance_appendix(
                    "",
                    holdout_meta=holdout_meta,
                    specialist_summary=spec_summary,
                    repro_meta=repro_meta,
                    review_notice=review_notice,
                )
                gov_p.parent.mkdir(parents=True, exist_ok=True)
                gov_p.write_text(gov_md, encoding="utf-8")
            except OSError:
                pass

        prov_hard, prov_warn, prov_metrics = [], [], {}
        if self._verify_runner is None or (self.app_dir / "data_collected" / "manifest.json").is_file():
            locked_dc = self._locked_contract_path()
            try:
                verifier.check_claim_provenance(self.app_dir, prov_hard, prov_warn, prov_metrics, locked_contract_path=locked_dc if locked_dc.is_file() else None)
            except Exception as exc:
                prov_hard.append(f"claim_provenance check raised: {exc}")

        model_spec_valid, model_spec_err = False, ""
        if ms_p.is_file() and not ms_p.is_symlink() and not ms_p.parent.is_symlink():
            try:
                import yaml as _yaml
                ms_doc = _yaml.safe_load(ms_p.read_text(encoding="utf-8"))
                if isinstance(ms_doc, dict) and len(ms_doc) >= 2:
                    if errs := verifier._validate_json_safe_tree(ms_doc):
                        model_spec_err = errs[0]
                    else:
                        model_spec_valid = True
                else:
                    model_spec_err = "output/model_spec.yaml must be a non-empty YAML mapping (>=2 keys)"
            except Exception as exc:
                model_spec_err = f"output/model_spec.yaml YAML parse error: {exc}"
        elif ms_p.is_symlink():
            model_spec_err = "output/model_spec.yaml must not be a symlink"

        cp_p = self.app_dir / "output" / "claim_provenance.json"
        cp_present, cp_metric = bool(cp_p.is_file() and not cp_p.is_symlink()), prov_metrics.get("claim_provenance_verified")
        cp_verified = (not prov_hard) if (cp_metric is not None or cp_present or prov_hard) else None
        repro_p = self.app_dir / "model" / "reproduce.py"
        repro_bytes = int(repro_p.stat().st_size) if (repro_p.is_file() and not repro_p.is_symlink()) else 0
        repro_broken = bool(repro_bytes and not (self.app_dir / "ma_lib").is_dir() and re.search(r"^\s*(?:from|import)\s+ma_lib\b", repro_p.read_text(encoding="utf-8", errors="replace"), re.M))
        diag_honesty = verifier.check_publication_brief_honesty(self.app_dir) if pub_p.is_file() and not pub_p.is_symlink() else []
        diag_audit = {
            "model_spec_present": bool(ms_p.is_file() and not ms_p.is_symlink() and ms_p.stat().st_size > 20),
            "model_spec_valid": model_spec_valid, "model_spec_error": model_spec_err or None,
            "claim_provenance_present": cp_present, "claim_provenance_summary": cp_metric,
            "claim_provenance_verified": cp_verified, "claim_provenance_hard_failures": prov_hard[:6],
            "publication_brief_honesty_issues": diag_honesty[:6],
            "reproduce_py_bytes": repro_bytes, "reproduce_py_thin_wrapper": bool(0 < repro_bytes < 1200),
            "reproduce_py_broken_ma_lib_import": repro_broken,
        }
        pub_bytes = int(pub_p.stat().st_size) if (pub_p.is_file() and not pub_p.is_symlink()) else 0
        has_report = pub_bytes > 500 or (rep_p.is_file() and not rep_p.is_symlink() and rep_p.stat().st_size > 500)
        diag_ok = bool(has_report and not diag_honesty and ((not ms_p.exists() and not ms_p.is_symlink()) or model_spec_valid) and (cp_verified is not False))
        return diag_ok, pub_bytes, [], diag_audit

    def _sync_claim_review_to_answer_json(self, review: dict[str, Any]) -> None:
        """Deterministically propagate final post-Stage-4b claim tiers & study_admission into output/answer.json (#559)."""
        if not isinstance(review, dict):
            return
        ans_p = self.app_dir / "output" / "answer.json"
        if not ans_p.is_file() or ans_p.is_symlink() or ans_p.parent.is_symlink():
            return
        try:
            ans_obj = json.loads(ans_p.read_text(encoding="utf-8"))
        except Exception:
            return
        if not isinstance(ans_obj, dict):
            return
        tiers = dict(review.get("claim_tiers") or {}) if isinstance(review.get("claim_tiers"), dict) else {}
        t_counts = dict(review.get("tier_counts") or {}) if isinstance(review.get("tier_counts"), dict) else {}
        study_adm = review.get("study_admission")
        if study_adm is not None:
            ans_obj["study_admission"] = str(study_adm)
        if tiers:
            ans_obj["claim_tiers"] = tiers
        if t_counts:
            ans_obj["tier_counts"] = t_counts
        ans_obj["claim_review_synced"] = True
        ans_obj["claim_review_overlay_source"] = "output/claim_review.json"
        adm_l = str(study_adm or "").strip().lower()
        if adm_l in ("block", "blocked", "blocked_calibration", "calibration_blocked") or review.get("should_hard_block") is True:
            ans_obj["decision_readiness"] = "blocked_by_critic"
        elif review.get("all_policy_claims_withheld") is True:
            ans_obj["decision_readiness"] = "exploratory_withheld"
        # Sync matching per-claim tier fields WITHOUT overwriting claim statements or verdict polarities (e.g. 'refuted')
        _RECOGNIZED_TIERS = frozenset({
            "high_confidence", "directional_conditional", "exploratory_withheld",
            "calibration_blocked", "blocked_by_critic",
        })
        _RECOGNIZED_STATUS_TIERS = _RECOGNIZED_TIERS | frozenset({"unblocked", "blocked", "magnitude_caveated", "pivotal_blocked"})
        for ck in ("claims", "claim_verdicts", "claim_statuses", "claim_confidence_tiers"):
            sub = ans_obj.get(ck)
            if isinstance(sub, dict) and tiers:
                for cid, tier_val in tiers.items():
                    if cid in sub:
                        if isinstance(sub[cid], dict):
                            sub[cid]["tier"] = tier_val
                            sub[cid]["confidence_tier"] = tier_val
                            cur_st = str(sub[cid].get("status") or "").strip().lower()
                            if cur_st in _RECOGNIZED_STATUS_TIERS:
                                sub[cid]["status"] = tier_val
                        elif isinstance(sub[cid], str) and sub[cid].strip().lower() in _RECOGNIZED_TIERS:
                            sub[cid] = tier_val
        try:
            fd_a, tmp_a = tempfile.mkstemp(prefix=".answer_sync_", suffix=".tmp", dir=str(ans_p.parent))
            try:
                with os.fdopen(fd_a, "w", encoding="utf-8") as afh:
                    afh.write(json.dumps(ans_obj, indent=2) + "\n")
                if ans_p.is_symlink():
                    os.unlink(tmp_a)
                else:
                    os.replace(tmp_a, ans_p)
            except Exception:
                try:
                    os.unlink(tmp_a)
                except OSError:
                    pass
                raise
        except OSError:
            pass

    def _refresh_post_stage5_verify_receipt(self, vrep: dict[str, Any], review: dict[str, Any] | None) -> dict[str, Any]:
        """Lightweight zero-subprocess receipt refresh after Stage 5 writes brief & governance_appendix.md (#559)."""
        updated = dict(vrep) if isinstance(vrep, dict) else {}
        metrics = dict(updated.get("metrics") or {}) if isinstance(updated.get("metrics"), dict) else {}
        warnings = list(updated.get("warnings") or [])
        pre_warn: list[str] = []
        try:
            verifier.check_brief_clean_preamble(self.app_dir, pre_warn, metrics)
        except Exception:
            pass
        for w in pre_warn:
            if w not in warnings:
                warnings.append(w)
        if isinstance(review, dict):
            if review.get("study_admission") is not None:
                metrics["claim_review_study_admission"] = str(review["study_admission"])
            open_piv = review.get("open_pivotal_fixable")
            if isinstance(open_piv, list):
                metrics["claim_review_open_high_pivotal"] = len(open_piv)
            r_verd = review.get("recheck_verdict") or review.get("verdict")
            if r_verd is not None:
                metrics["claim_review_recheck_verdict"] = str(r_verd)
        updated["metrics"] = metrics
        updated["warnings"] = warnings
        rep_p = self.app_dir / "v3_verify_report.json"
        if not self.app_dir.is_symlink() and not rep_p.is_symlink() and (rep_p.is_file() or self._verify_runner is None):
            try:
                fd_r, tmp_r = tempfile.mkstemp(prefix=".v3_vrep_", suffix=".tmp", dir=str(self.app_dir))
                try:
                    with os.fdopen(fd_r, "w", encoding="utf-8") as rfh:
                        rfh.write(json.dumps(updated, indent=2) + "\n")
                    if rep_p.is_symlink():
                        os.unlink(tmp_r)
                    else:
                        os.replace(tmp_r, rep_p)
                except Exception:
                    try:
                        os.unlink(tmp_r)
                    except OSError:
                        pass
                    raise
            except OSError:
                pass
        return updated

    def _publish(
        self, context: _RunContext, s2_session: str, vrep: dict[str, Any], review_notice: str, critic_review_complete: bool,
        *, review: dict[str, Any] | None = None,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Stage 5: Strictly read-only IMRaD publication brief + SHA-256 lock + honesty verification."""
        pub_ok, pub_bytes, mutated, honesty_issues, rejected, docx_info, bundle_info = False, 0, [], [], False, None, None
        cold_reader_info: dict[str, Any] = {"ran": False, "verdict": "SKIPPED", "n_opaque": 0, "polished": False}
        can_pub = bool(vrep.get("ok") or self._can_publish_with_caveats(vrep))
        handoff.write_handoff(self.app_dir, verification=vrep, publication="pending", claim_review=review)
        rem_s5 = self._remaining_run_s()
        eligible = bool(can_pub and (critic_review_complete or self.cfg.allow_unreviewed_publish))
        dl_skip = bool(eligible and rem_s5 is not None and rem_s5 < 60)
        if eligible and not dl_skip:
            if self.cfg.enable_holdout_seal and self._seal_mgr.load_ledger().get("configured"):
                self._seal_mgr.export_audit_json()
            self._save_snapshot()
            pre_hashes = self._hash_locked_files()
            s5_prompt = STAGE5_PUBLISH_PROMPT + (DEEP_STAGE5_ADDENDUM if context.is_deep else "") + self._format_intervention_contract_note()
            if isinstance(review, dict) and (review.get("claim_tiers") or review.get("tier_counts")):
                polarities = {
                    cid: c.get("verdict_polarity")
                    for cid, c in (review.get("claims") or {}).items()
                    if isinstance(c, dict) and c.get("verdict_polarity")
                }
                tier_ctx: dict[str, Any] = {
                    "study_admission": review.get("study_admission"),
                    "tier_counts": dict(review.get("tier_counts") or {}),
                    "claim_tiers": dict(review.get("claim_tiers") or {}),
                }
                if review.get("policy_tier_counts"):
                    tier_ctx["policy_tier_counts"] = dict(review["policy_tier_counts"])
                    tier_ctx["all_policy_claims_withheld"] = bool(review.get("all_policy_claims_withheld"))
                if polarities:
                    tier_ctx["verdict_polarities"] = polarities
                s5_prompt += "\n\n## Authoritative Claim Confidence Tiers (Carry Into In-Brief Decision Summary Box)\n" + json.dumps(tier_ctx, indent=2) + "\n"
            rev_adm = str(review.get("study_admission") or "").strip().lower() if isinstance(review, dict) else ""
            if isinstance(review, dict) and (
                review.get("all_policy_claims_withheld")
                or review.get("should_hard_block")
                or review.get("calibration_blocked")
                or rev_adm in ("block", "blocked", "blocked_calibration", "calibration_blocked")
            ):
                s5_prompt += (
                    "\n**Policy-Withholding Gate:** All formal policy claims are `exploratory_withheld` (or `study_admission=block`). "
                    "In `output/publication_brief.md`, `**Recommended strategy:**` MUST state that policy recommendations are withheld / exploratory only, "
                    "and modeled policy ICERs / intervention rankings MUST be omitted from all headline sections and tables (confine any exploratory diagnostics "
                    "strictly inside a trailing `## Quarantined Diagnostics — Do Not Use for Policy` section).\n"
                )
            if isinstance(vrep.get("metrics"), dict) and vrep["metrics"].get("prior_posterior_tension_params"):
                tp_list = [t for t in vrep["metrics"]["prior_posterior_tension_params"] if isinstance(t, dict)][:15]
                if tp_list:
                    tp_lines = []
                    for t in tp_list:
                        safe_nm = re.sub(r"[^A-Za-z0-9_.\-/ ]", "", str(t.get("name") or ""))[:64]
                        if safe_nm:
                            tp_lines.append(f"- `{safe_nm}` (z_shift={t.get('z_shift')}, outside_prior_95_frac={t.get('outside_prior_95_frac')})")
                    if tp_lines:
                        s5_prompt += (
                            "\n\n## Mandatory Prior-vs-Posterior Tension Disclosure\n"
                            "The following parameters shifted substantially outside prior support (`PRIOR_POSTERIOR_TENSION`) and MUST be explicitly explained in the brief:\n"
                            + "\n".join(tp_lines)
                            + "\n"
                        )
            if review_notice:
                s5_prompt += "\nThe following findings remain unresolved. Carry them into the credibility scope and qualify affected conclusions throughout (route raw governance/audit trace to `output/governance_appendix.md`, NOT above `# <Title>`). Keep other conclusions that have their own evidence.\n\n" + review_notice
            if not vrep.get("ok"):
                s5_prompt += "\n\n## Mandatory Unresolved Verification Caveats (Disclose Prominently in Credibility Scope)\n" + "\n".join(f"- {hf}" for hf in (vrep.get("hard_failures") or [])[:10]) + "\n"
            elif isinstance(vrep.get("metrics"), dict) and vrep["metrics"].get("posterior_rhat_borderline"):
                s5_prompt += f"\n\n## Mandatory Mixing Caveat (Disclose in Credibility Scope)\n- Posterior chain mixing was borderline (`R-hat={vrep['metrics'].get('posterior_rhat')}`, > 1.05 and <= 1.20).\n"
            s5_session = f"{s2_session}_s5_publish"
            self._call_builder(
                "stage5_publish_imrad",
                "Read the finalized verified workspace files (`decision_contract.yaml`, `output/report.md`, `output/answer.json`, `output/scenarios.csv`, `output/sensitivity.json`, `output/holdout_eval.json`, `output/calibration.json`, `output/claim_review.json`, `output/bibliography.json`) on disk — do NOT edit any locked file.\n\n"
                + s5_prompt,
                resume=False, budget=self._builder_cap(49.0, context.budget_scale, min_headroom=4.0), session_id=s5_session, effort="medium",
            )
            post_hashes = self._hash_locked_files()
            mutated = sorted(k for k in set(pre_hashes) | set(post_hashes) if pre_hashes.get(k) != post_hashes.get(k))
            pub_p = self.app_dir / "output" / "publication_brief.md"
            if mutated:
                self._restore_snapshot()
                pub_p.unlink(missing_ok=True)
                rejected, vrep = True, self._run_verify(stage="full")
            elif pub_p.is_file() and not pub_p.is_symlink() and not pub_p.parent.is_symlink():
                # Zero-context Cold-Reader boundary: fresh critic sees ONLY publication_brief.md inside an empty dir.
                if (
                    self.cfg.enable_stage5_cold_reader
                    and pub_p.stat().st_size > 1500
                    and ((rem_cr := self._remaining_run_s()) is None or rem_cr > 240)
                ):
                    brief_txt = pub_p.read_text(encoding="utf-8", errors="replace")
                    with tempfile.TemporaryDirectory(prefix="v3_cold_reader_") as cold_td:
                        cr_res = self._call_critic(
                            "stage5_cold_reader",
                            STAGE5_COLD_READER_PROMPT.format(brief_markdown=brief_txt),
                            budget=1.5, home_suffix="_cold_reader", cwd=Path(cold_td),
                        )
                    cr_obj = extract_json_object(cr_res.get("final_text") or "") or {}
                    cr_verdict = str(cr_obj.get("verdict") or "CLEAR").strip().upper()
                    opaque_items = [it for it in (cr_obj.get("opaque_items") or []) if it][:6]
                    cold_reader_info = {
                        "ran": True, "verdict": cr_verdict, "n_opaque": len(opaque_items), "polished": False,
                    }
                    if cr_verdict == "REVISE" and opaque_items and ((rem_p := self._remaining_run_s()) is None or rem_p > 180):
                        self._call_builder(
                            "stage5_cold_read_polish",
                            "A fresh senior policy reader with ZERO access to your code, data, or appendix read `output/publication_brief.md` cold and flagged these unclear spots:\n"
                            f"```json\n{json.dumps(opaque_items, indent=2)}\n```\n"
                            "Edit ONLY `output/publication_brief.md` to make each flagged item self-explanatory in plain English. "
                            "Keep EVERY number, confidence interval, table value, and caveat identical — do NOT touch any locked file in `model/`, `data_collected/`, or `output/`.",
                            resume=True, budget=self._builder_cap(50.0, context.budget_scale, min_headroom=2.0),
                            session_id=s5_session, effort="low", disallowed_tools=("Agent",),
                        )
                        post_cr_hashes = self._hash_locked_files()
                        cr_mut = sorted(k for k in set(pre_hashes) | set(post_cr_hashes) if pre_hashes.get(k) != post_cr_hashes.get(k))
                        if cr_mut:
                            mutated, rejected = cr_mut, True
                            self._restore_snapshot()
                            pub_p.unlink(missing_ok=True)
                            vrep = self._run_verify(stage="full")
                        else:
                            cold_reader_info["polished"] = True
                if not rejected and pub_p.is_file() and not pub_p.is_symlink() and not pub_p.parent.is_symlink():
                    honesty_issues = verifier.check_publication_brief_honesty(self.app_dir)
                    if honesty_issues and ((rem_h := self._remaining_run_s()) is None or rem_h > 120):
                        self._call_builder(
                            "stage5_publish_honesty_fix",
                            "Edit ONLY `output/publication_brief.md` (do NOT touch any model/ or other output/ files!) to fix the following publication-brief honesty/governance issue(s):\n" + "\n".join(f"- {i}" for i in honesty_issues),
                            resume=True, budget=self._builder_cap(50.0, context.budget_scale, min_headroom=2.0), session_id=s5_session, effort="medium",
                        )
                        post_fix_hashes = self._hash_locked_files()
                        fix_mut = sorted(k for k in set(pre_hashes) | set(post_fix_hashes) if pre_hashes.get(k) != post_fix_hashes.get(k))
                        if fix_mut:
                            mutated, rejected, honesty_issues = fix_mut, True, []
                            self._restore_snapshot()
                            pub_p.unlink(missing_ok=True)
                            vrep = self._run_verify(stage="full")
                        else:
                            honesty_issues = ["output/publication_brief.md became a symlink after honesty fix"] if (pub_p.is_symlink() or pub_p.parent.is_symlink()) else verifier.check_publication_brief_honesty(self.app_dir)
                if not rejected and pub_p.is_file() and not pub_p.is_symlink() and not pub_p.parent.is_symlink():
                    try:
                        bundle_info = publish.prepare_clean_publication_bundle(self.app_dir, review_notice=review_notice)
                    except (ValueError, OSError) as exc:
                        honesty_issues = [*honesty_issues, str(exc)]
                    pub_bytes = int(pub_p.stat().st_size)
                    pub_ok = pub_bytes > 4000 and not honesty_issues
        self._publication_status = ("published_with_caveats" if (review_notice or not vrep.get("ok")) else "published") if pub_ok else ("rejected_mutated_files" if rejected else ("deadline_skipped_verified" if dl_skip else "skipped_or_blocked"))
        # Issue #540: Always emit authoritative quarantine-mode output/governance_appendix.md whenever Stage 5 is blocked/skipped/not-ok
        gov_p = self.app_dir / "output" / "governance_appendix.md"
        gov_safe = not gov_p.is_symlink() and not gov_p.parent.is_symlink()
        if gov_safe and (not pub_ok or not gov_p.is_file()):
            try:
                seal_led_gov = self._seal_mgr.load_ledger() if self.cfg.enable_holdout_seal else {}
                try:
                    hl_gov = int(seal_led_gov.get("holdout_looks") or 0)
                except (TypeError, ValueError):
                    hl_gov = 0
                holdout_meta_gov: dict[str, Any] = {
                    "seal_status": str(seal_led_gov.get("seal_status") or "not_configured"),
                    "holdout_looks": hl_gov,
                }
                if seal_led_gov.get("pre_unlock_seal_status"):
                    holdout_meta_gov["pre_unlock_seal_status"] = seal_led_gov["pre_unlock_seal_status"]
                if seal_led_gov.get("n_rows_stripped") is not None:
                    holdout_meta_gov["n_rows_stripped"] = seal_led_gov["n_rows_stripped"]
                spec_gov: dict[str, Any] = dict(review) if isinstance(review, dict) else {}
                hard_codes_gov = sorted({verifier.classify_hard_failure_code(h) for h in (vrep.get("hard_failures") or [])})
                open_piv_gov = len(spec_gov.get("open_pivotal_fixable") or []) + len(spec_gov.get("pivotal_blocked_claims") or [])
                spec_gov["status"] = self._publication_status
                spec_gov["study_admission"] = (
                    "block" if (not vrep.get("ok") or rejected or not critic_review_complete)
                    else str(spec_gov.get("study_admission") or "exploratory_withheld")
                )
                spec_gov["open_pivotal_count"] = open_piv_gov
                repro_meta_gov: dict[str, Any] = {
                    "ok": bool(vrep.get("ok")),
                    "status": self._publication_status,
                    "study_admission": spec_gov["study_admission"],
                    "open_pivotal_count": open_piv_gov,
                    "hard_codes": hard_codes_gov,
                    "hard_failures": list(vrep.get("hard_failures") or [])[:10],
                }
                gov_md = brief_format.build_governance_appendix(
                    "",
                    holdout_meta=holdout_meta_gov,
                    specialist_summary=spec_gov,
                    repro_meta=repro_meta_gov,
                    review_notice=review_notice,
                )
                gov_p.parent.mkdir(parents=True, exist_ok=True)
                if not pub_ok and gov_p.is_file() and not gov_p.is_symlink():
                    try:
                        self.log_dir.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(gov_p, self.log_dir / "pre_quarantine_governance_appendix.md")
                    except OSError:
                        pass
                fd_g, tmp_gov = tempfile.mkstemp(prefix=".gov_appendix_", suffix=".tmp", dir=str(gov_p.parent))
                try:
                    with os.fdopen(fd_g, "w", encoding="utf-8") as gfh:
                        gfh.write(gov_md)
                    if gov_p.is_symlink():
                        os.unlink(tmp_gov)
                    else:
                        os.replace(tmp_gov, gov_p)
                except Exception:
                    try:
                        os.unlink(tmp_gov)
                    except OSError:
                        pass
                    raise
            except (OSError, ValueError, TypeError):
                pass
        gov_path_out = (
            ((bundle_info or {}).get("governance_appendix_path") if pub_ok else None)
            or (str(gov_p) if gov_safe and gov_p.is_file() and not gov_p.is_symlink() else None)
        )
        self._write_calibration_dashboard()
        vrep = self._refresh_post_stage5_verify_receipt(vrep, review)
        handoff.write_handoff(self.app_dir, verification=vrep, publication=self._publication_status, claim_review=review)
        export_status = "not_requested"
        if self.cfg.export_docx:
            export_status = "no_accepted_brief"
            if pub_ok:
                try:
                    docx_info, export_status = handoff.export_docx(self.app_dir), "exported"
                except Exception as exc:
                    export_status = "retryable_error"
                    print(f"[v3] Word export failed: {exc}", flush=True)
        return vrep, {
            "stage5_pub_brief_ok": pub_ok, "stage5_pub_brief_bytes": pub_bytes, "stage5_mutated_files": mutated,
            "stage5_pub_honesty_issues": honesty_issues, "stage5_rejected_mutated": rejected,
            "stage5_governance_appendix_path": gov_path_out,
            "stage5_brief_lint": (bundle_info or {}).get("lint"),
            "stage5_cold_reader": cold_reader_info,
            "stage5_docx": docx_info, "docx_export_status": export_status,
            "benchmark_grade": "external", "modeling_handoff": handoff.HANDOFF,
        }
