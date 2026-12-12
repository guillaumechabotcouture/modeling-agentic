"""Core 5-stage (+ Stage 1.5/2a Consortium Box's Loop + Stage 2a.5 pre-policy gate) orchestrator for modeling-agentic v3.

Stages:
  - Stage 1: Primary data acquisition, interactive Python forensics, and 50-line scope contract
  - Stage 1.5 (v3.4.0 Consortium): Pre-code Physics & Formulation Memo + cross-family pre-code physics critique
  - Stage 2a-Parallel (v3.4.0 Consortium): Isolated cross-family prototype exploration (Charter A || Charter B)
      -> deterministic pre-holdout free-run bake-off -> multimodal cross-family Mechanism Autopsy
  - Stage 2a: Mechanistic model (fresh-context Adversarial Box's Loop Model v2 when consortium active),
      Bayesian calibration, identifiability, trial replay & calibration plots
  - Stage 2a.5 (Dual Pre-Policy Gate): Parallel multimodal visual-cal critic + mechanistic/benchmark critic
  - Stage 2b: Policy counterfactuals, paired PSA, fiscal caps, clean-room reproduce.py & working report
  - Stage 3: Deterministic exit verifier (v3.verifier) + up to N fast repairs + monotonic snapshot
  - Stage 4a: 3-Way parallel cross-family specialist critics (S1 math prose-free + S2 multimodal visual/cal
              prose-free + S3 policy/prose), priority-capped at <=4 HIGH + <=2 MEDIUM -> surgical repair
  - Stage 4b: Fast cross-family sign-off -> sync fix -> mandatory post-sync verifier re-gate + rollback safety
  - Stage 5: Strictly read-only post-sign-off IMRaD publication_brief.md (SHA-256 locked working files)
             + optional styled .docx export via v3.publish
"""
from __future__ import annotations

import concurrent.futures
import csv
import fcntl
import hashlib
import json
import math
import os
import re
import shutil
import statistics
import tempfile
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

from v3 import __version__, claim_review, handoff, verifier
from v3.adapters import run_claude, run_codex
from v3.adapters._proc import accepts_kwarg
from v3.adapters.codex_cli import DEFAULT_CODEX_FALLBACK_MODEL, DEFAULT_CODEX_MODEL
from v3.holdout_seal import HoldoutSealManager, hash_tree_recursive
from v3.lib.compute import compute_status
from v3.prompts import (
    CAL_VISUAL_CRITIC_PROMPT,
    CLOUD_BURST_ADDENDUM,
    CRITIC_SIGNOFF_PROMPT,
    DEEP_STAGE1_ADDENDUM,
    DEEP_STAGE2A5_ADDENDUM,
    DEEP_STAGE2A_ADDENDUM,
    DEEP_STAGE2B_ADDENDUM,
    DEEP_STAGE5_ADDENDUM,
    SPEC_MATH_PROMPT,
    SPEC_POLICY_PROSE_PROMPT,
    SPEC_VISUAL_CAL_PROMPT,
    STAGE125_DATA_CRITIC_PROMPT,
    STAGE125_TOPUP_PROMPT,
    STAGE15_PHYSICS_CRITIQUE_PROMPT,
    STAGE15_PHYSICS_MEMO_PROMPT,
    STAGE1_PROMPT,
    STAGE2A5_PIVOTAL_BACKTRACK_PROMPT,
    STAGE2A_AUTOPSY_PROMPT,
    STAGE2A_BOXLOOP_V2_PROMPT,
    STAGE2A_CONSORTIUM_CHARTER_PROMPT,
    STAGE2A_G1_AUTOPSY_PROMPT,
    STAGE2A_G1_REPAIR_PROMPT,
    STAGE2A_MECH_CRITIC_PROMPT,
    STAGE2A_PROMPT,
    STAGE2A_REPAIR_PROMPT,
    STAGE2B_PROMPT,
    STAGE3_REPAIR_PROMPT,
    STAGE4B_SYNC_PROMPT,
    STAGE4_REPAIR_PROMPT,
    STAGE5_BLOCKED_DIAGNOSTIC_PROMPT,
    STAGE5_PUBLISH_PROMPT,
)


from v3.consortium import (
    _prototype_has_usable_artifacts,
    _score_single_prototype,
    prepare_consortium_workspace,
    run_consortium_and_autopsy,
    score_consortium_prototypes,
)
from v3.snapshots import (
    _ignore_symlinks,
    _parse_critic_verdict,
    _to_float_safe,
    compute_exact_total_cost,
    evaluate_repair_progress,
    extract_json_object,
    merge_specialist_issues,
    restore_workspace_snapshot,
    save_workspace_snapshot,
    score_workspace_state,
    write_study_ledger,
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
    mode: str = "standard"  # "standard" or "deep" (competing-hypothesis structural ensembles)
    consortium_boxloop: bool | None = None  # None -> auto-enabled in mode="deep", off in "standard"
    consortium_timeout_s: int | None = None  # Optional per-thread cap; None = unlimited while streaming output
    enable_consortium_b_fallback: bool = True
    compute_mode: str = "auto"  # "local", "auto", or "coiled"
    compute_cap_core_hours: float | None = None
    max_cal_repairs: int = 4
    max_verify_repairs: int = 3
    idle_timeout_s: int = 480  # True stall/freeze watchdog (seconds without output)
    run_deadline_s: int | None = None  # Optional outer run deadline (Harbor passes exec_timeout_sec - 600)
    max_budget_usd: float | None = None  # Default None = uncapped Claude CLI calls (no tight dollar cutoffs!)
    enforce_budget_caps: bool = False  # Opt-in legacy per-stage CLI dollar caps (telemetry budgets always tracked)
    enable_holdout_seal: bool = True  # Host-managed transactional pre-holdout seal when declared in contract
    enable_g1_structural_autopsy: bool = True  # One pre-holdout G0->G1 cross-model repair on structural failures
    diminishing_returns_rel_tol: float = 0.05  # Stop repair loops when relative gain < 5% & no hard fail cleared
    allow_unreviewed_publish: bool = False  # Block Stage 5 if all mandatory Stage 4a/4b critics returned ERROR
    enable_stage125_gate: bool = True
    enable_stage2a5_mech_gate: bool = True
    consolidate_stage2a5_repairs: bool | None = None  # None -> auto-enabled in mode="deep" (skip duplicate middle repair before pivotal backtrack)
    export_docx: bool = False
    repro_timeout_s: int = 420
    extra_pythonpath: str | None = None
    snapshot_dir: Path | None = None
    state_dir: Path | None = None
    launcher: str | None = None
    resume_from: str | None = None
    prepared_intake: bool = False


CHECKPOINTS = ("calibration_review", "policy")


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
        self,
        config: V3Config,
        *,
        builder_runner: Callable[..., dict[str, Any]] | None = None,
        critic_runner: Callable[..., dict[str, Any]] | None = None,
        peer_runner: Callable[..., dict[str, Any]] | None = None,
        verify_runner: Callable[..., dict[str, Any]] | None = None,
    ) -> None:
        self.cfg = config
        self.app_dir = config.app_dir.resolve()
        self.log_dir = config.log_dir.resolve()
        # P0-1 Fix: Default state_dir lives in an ephemeral 0700 temp dir OUTSIDE log_dir so
        # credential files (e.g. Codex auth.json) never land in collected log trees or leak across runs!
        self._ephemeral_state = config.state_dir is None
        if config.state_dir is not None:
            self.state_dir = config.state_dir.resolve()
        else:
            self.state_dir = Path(tempfile.mkdtemp(prefix="v3_state_")).resolve()
            os.chmod(self.state_dir, 0o700)
        self.snap_dir = (config.snapshot_dir or (self.state_dir / "verified_snapshot")).resolve()
        self._builder_runner = builder_runner
        self._critic_runner = critic_runner
        self._peer_runner = peer_runner
        self._verify_runner = verify_runner
        self._stage_extra_env: dict[str, str] = {}
        self._builder_cum_cost_usd: float = 0.0
        self._builder_reported_cum_usd: float = 0.0
        self._builder_last_cap_usd: float = 0.0
        self._run_t0: float = 0.0
        self._run_deadline_mono: float | None = None
        self._final_meta_written: bool = False
        self._critic_mutations: list[dict[str, Any]] = []
        self._repair_progress_log: list[dict[str, Any]] = []
        self._seal_mgr = HoldoutSealManager(self.app_dir, self.state_dir)
        self._seal_active: bool = False
        self._g1_repair_status: str = "not_needed"
        self._publication_status: str = "pending"
        self._last_checkpoint: str | None = None
        self._stage125_summary: dict[str, Any] = {}
        self._prior_attempt_stages: list[dict[str, Any]] = []
        self._prior_attempt_cost_usd: float = 0.0
        self._stages_lock = threading.Lock()
        self._meta_lock = threading.Lock()
        self.stages: list[dict[str, Any]] = []

    def _remaining_run_s(self) -> float | None:
        if self._run_deadline_mono is None:
            return None
        return max(0.0, self._run_deadline_mono - time.monotonic())

    def _clamp_stage_timeout(
        self, requested_s: int | None = None, *, reserve_s: int = 120, min_s: int = 60,
    ) -> int | None:
        rem = self._remaining_run_s()
        if rem is None:
            return int(requested_s) if (requested_s is not None and int(requested_s) > 0) else None
        # Never grant extra runway past an expired outer deadline.
        avail = max(1, int(rem - reserve_s)) if rem > reserve_s else max(1, int(rem))
        if requested_s is None or int(requested_s) <= 0:
            return avail
        return max(1, min(int(requested_s), avail))

    def _cal_stage_timeout(
        self,
        *,
        max_share_of_run: float = 0.25,
        downstream_reserve_share: float = 0.30,
        min_floor_s: int = 900,
    ) -> int | None:
        """Per-stage soft wall-clock cap for Stage 2a / 2a.5 on long runs (>=3600s) so slow calibration
        passes never starve downstream Stage 2b policy, Stage 4a/4b critics, and Stage 5 publication."""
        dl = self.cfg.run_deadline_s
        rem = self._remaining_run_s()
        if dl is None or dl < 3600 or rem is None:
            return None
        cap_by_share = int(round(float(dl) * max_share_of_run))
        reserve_s = int(round(float(dl) * downstream_reserve_share))
        cap_by_reserve = int(round(rem - reserve_s))
        if cap_by_reserve < min_floor_s:
            # Already close to reserve: grant bounded tail runway without starving outer deadline.
            return max(300, min(min_floor_s, int(rem - 120))) if rem > 420 else None
        return max(min_floor_s, min(cap_by_share, cap_by_reserve))

    def _locked_contract_path(self) -> Path:
        return self.state_dir / "sealed_vault" / "decision_contract_locked.yaml"

    def _lock_intake_contract(self) -> None:
        """Freeze Stage-1/1.25 decision_contract.yaml into private host state once before Stage 2a begins."""
        dst = self._locked_contract_path()
        if dst.is_file():
            return
        src = self.app_dir / "decision_contract.yaml"
        if src.is_file() and not src.is_symlink():
            try:
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst)
            except OSError:
                pass

    def _active_claim_metadata(self) -> dict[str, dict[str, Any]]:
        """Read claim types and manifest-verified citable origins from the intake-locked contract."""
        locked = self._locked_contract_path()
        src = locked if (locked.is_file() and not locked.is_symlink()) else (self.app_dir / "decision_contract.yaml")
        meta = claim_review.read_claim_metadata(src)
        if not meta:
            return {}
        # When manifest.json is present, confirm empirical_forensic data_files actually exist in the verified manifest
        # (allowing holdout-seal quarantined files while the pre-holdout seal is active).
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
                    doc = {}
            for entry in meta.values():
                verified_dfs: list[str] = []
                for df in entry.get("data_files") or []:
                    norm = verifier._normalize_rel_data_path(df)
                    if norm and (
                        norm in verified_files
                        or (self._seal_active and verifier._matches_seal_quarantine(norm, doc))
                    ):
                        verified_dfs.append(norm)
                entry["verified_data_files"] = verified_dfs
                entry["has_empirical_origin"] = bool(verified_dfs or (entry.get("bib_refs") or []))
        return meta

    def _write_meta_atomic(self, meta: dict[str, Any]) -> None:
        """Atomically write v3_run_meta.json to app_dir and log_dir so external kills never corrupt telemetry."""
        payload = json.dumps(meta, indent=2)
        with self._meta_lock:
            for dst_dir in (self.app_dir, self.log_dir):
                try:
                    dst_dir.mkdir(parents=True, exist_ok=True)
                    fd, tmp_name = tempfile.mkstemp(prefix=".v3_meta_", suffix=".tmp", dir=str(dst_dir))
                    try:
                        with os.fdopen(fd, "w", encoding="utf-8") as fh:
                            fh.write(payload)
                        os.replace(tmp_name, dst_dir / "v3_run_meta.json")
                    except Exception:
                        try:
                            os.unlink(tmp_name)
                        except OSError:
                            pass
                except OSError:
                    pass

    def _flush_partial_meta(self, *, status: str = "in_progress", **details: Any) -> dict[str, Any]:
        """Flush incremental cost, token, and stage metadata after every stage or unexpected abort."""
        with self._stages_lock:
            stages_copy = list(self.stages)
        b_cost, c_cost, t_cost = compute_exact_total_cost(stages_copy, self.cfg.builder)
        seal_led = self._seal_mgr.load_ledger()
        partial = {
            "version": __version__,
            "status": status,
            "resumed_from": self.cfg.resume_from,
            "last_checkpoint": self._last_checkpoint,
            "mode": self.cfg.mode,
            "launcher": self.cfg.launcher,
            "seal_status": seal_led.get("seal_status", "not_configured"),
            "holdout_looks": int(seal_led.get("holdout_looks", 0)),
            "g1_repair_status": self._g1_repair_status,
            "stage125_data_gate": dict(self._stage125_summary),
            "publication_status": self._publication_status,
            "builder": f"{self.cfg.builder}:{self.cfg.builder_model}",
            "critic": f"{self.cfg.critic}:{self.cfg.critic_model}",
            "critic_fallback_model": self.cfg.critic_fallback_model,
            "total_seconds": round(time.monotonic() - self._run_t0, 1) if self._run_t0 > 0 else 0.0,
            "builder_cost_usd": b_cost,
            "critic_cost_usd": c_cost,
            "total_cost_usd": t_cost,
            "prior_attempt_cost_usd": round(self._prior_attempt_cost_usd, 4),
            "prior_attempt_stages": list(self._prior_attempt_stages),
            "cumulative_cost_including_prior_attempts_usd": round(t_cost + self._prior_attempt_cost_usd, 4),
            "total_input_tokens": sum(int(s.get("input_tokens") or 0) for s in stages_copy),
            "total_cached_tokens": sum(int(s.get("cached_tokens") or 0) for s in stages_copy),
            "total_output_tokens": sum(int(s.get("output_tokens") or 0) for s in stages_copy),
            "critic_mutations": list(self._critic_mutations),
            "repair_progress_log": list(self._repair_progress_log),
            "stages": stages_copy,
            **details,
        }
        self._write_meta_atomic(partial)
        return partial

    def _score_workspace_state(self, vrep: dict[str, Any], *, n_high_critiques: int = 0) -> dict[str, Any]:
        """Compute deterministic lexicographic progress score for diminishing-returns stopping & rollback."""
        return score_workspace_state(self.app_dir, vrep, n_high_critiques=n_high_critiques)

    def _handle_critic_mutations(
        self,
        critic_results: list[tuple[str, dict[str, Any]]],
        *,
        stage_label: str,
        restore_from_snapshot: bool,
    ) -> list[str]:
        """P0-2 Fix: Detect, log, and roll back any files mutated by a read-only critic."""
        mutated: list[str] = []
        for cname, res in critic_results:
            files = [str(f) for f in (res.get("read_only_mutations") or []) if f]
            if files:
                mutated.extend(files)
                self._critic_mutations.append({"stage": stage_label, "critic": cname, "files": files})
        if not mutated:
            return []
        uniq = sorted(set(mutated))
        print(
            f"[v3] SECURITY/INTEGRITY: read-only critic mutated {len(uniq)} file(s) during {stage_label}: "
            f"{uniq[:5]}; restoring verified state & re-verifying...",
            flush=True,
        )
        if restore_from_snapshot:
            self._restore_snapshot()
        return uniq

    def _builder_cap(self, base_usd: float, budget_scale: float, *, min_headroom: float = 4.0) -> float:
        """Return a monotonic, cumulative-spend-aware builder cap so repair stages never stall at 0 turns."""
        scaled = round(base_usd * budget_scale, 2)
        floor_cap = round(max(self._builder_cum_cost_usd + min_headroom, self._builder_last_cap_usd), 2)
        cap = max(scaled, floor_cap)
        self._builder_last_cap_usd = cap
        return cap

    def _find_output_pngs(self, cal_only: bool = False) -> list[str]:
        out_d = self.app_dir / "output"
        if not out_d.is_dir():
            return []
        pngs = sorted(out_d.glob("*.png"))
        if cal_only:
            cals = [p for p in pngs if re.search(r"cal|fit|holdout|credib|bench|fig1|fig2", p.name, re.I)]
            pngs = cals or pngs[:2]
        return [str(p) for p in pngs[:6]]

    def _hash_locked_files(self, root: Path | None = None, *, include_publication: bool = False) -> dict[str, str]:
        return handoff.artifact_hashes(root or self.app_dir, include_brief=include_publication)

    def _can_publish_with_caveats(self, vrep: dict[str, Any]) -> bool:
        """Allow Stage 5 read-only brief (with explicit caveats) when core deliverables, clean-room repro,
        numeric invariants, and posterior convergence are intact and ONLY residual fit warnings remain."""
        if vrep.get("ok"):
            return True
        req = (
            self.app_dir / "model" / "reproduce.py",
            self.app_dir / "output" / "model_spec.yaml",
            self.app_dir / "output" / "bibliography.json",
            self.app_dir / "output" / "calibration.json",
            self.app_dir / "output" / "calibration_fit.csv",
            self.app_dir / "output" / "scenarios.csv",
            self.app_dir / "output" / "sensitivity.json",
            self.app_dir / "output" / "answer.json",
            self.app_dir / "output" / "report.md",
        )
        if not all(p.is_file() and not p.is_symlink() and p.stat().st_size > 0 for p in req):
            return False
        hfs = [str(x) for x in (vrep.get("hard_failures") or [])]
        if not hfs:
            return True
        # v3.5.2 Typed-Code Whitelist: ONLY allow caveat-disclosed publication when EVERY remaining
        # hard failure is a soft calibration-fit code (NEVER convergence, dt, coupling, baseline, or schema bugs!)
        raw_codes = vrep.get("hard_codes")
        if isinstance(raw_codes, list) and len(raw_codes) == len(hfs):
            codes = [str(c) for c in raw_codes]
        else:
            codes = [verifier.classify_hard_failure_code(hf) for hf in hfs]
        return all(c in verifier.CAVEAT_PUBLISHABLE_CODES for c in codes)

    def _save_snapshot(
        self, target_dir: Path | None = None, *, checkpoint: dict[str, Any] | None = None,
    ) -> None:
        """Atomically snapshot model/, output/, data_collected/, and decision_contract.yaml (symlink-safe)."""
        save_workspace_snapshot(self.app_dir, target_dir or self.snap_dir, checkpoint=checkpoint)

    def _restore_snapshot(self, source_dir: Path | None = None, *, exact: bool = False) -> bool:
        return restore_workspace_snapshot(
            self.app_dir,
            source_dir or self.snap_dir,
            exact=exact,
            seal_mgr=self._seal_mgr if self.cfg.enable_holdout_seal else None,
        )

    def _record_stage(
        self,
        tag: str,
        res: dict[str, Any],
        *,
        role: str,
        session_id: str | None = None,
        cumulative_session: bool = False,
    ) -> None:
        rec = {
            "stage": tag,
            "role": role,
            "session_id": session_id,
            "cumulative_session": cumulative_session,
            **{k: v for k, v in res.items() if k != "final_text"},
        }
        with self._stages_lock:
            self.stages.append(rec)
        if self._run_t0 > 0:
            self._flush_partial_meta(status="in_progress")

    def _record_decision(
        self,
        gate: str,
        decision: str,
        *,
        reason: str = "",
        inputs: dict[str, Any] | None = None,
        candidate: dict[str, Any] | None = None,
    ) -> None:
        """Append a structured gate-decision event to `log_dir/decision_trace.jsonl` for $0 offline gating replay.

        Preserves candidate metrics BEFORE any snapshot rollback so alternative gating/simplification rules can
        be evaluated post-hoc across archived runs without re-running LLMs.
        """
        try:
            self.log_dir.mkdir(parents=True, exist_ok=True)
            _, _, tot_cost = compute_exact_total_cost(self.stages, self.cfg.builder)
            rec = {
                "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "gate": gate,
                "decision": decision,
                "reason": reason,
                "elapsed_s": round(time.monotonic() - self._run_t0, 2) if self._run_t0 > 0 else 0.0,
                "total_cost_usd": tot_cost,
                "inputs": inputs or {},
                "candidate": candidate or {},
            }
            with (self.log_dir / "decision_trace.jsonl").open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, default=str) + "\n")
        except OSError:
            pass

    def _call_builder(
        self,
        tag: str,
        prompt: str,
        *,
        resume: bool,
        budget: float = 12.0,
        timeout_s: int | None = None,
        cwd: Path | None = None,
        cfg_dir_override: Path | None = None,
        session_id: str = "builder_main",
        track_main_cap: bool = True,
        effort: str | None = None,
    ) -> dict[str, Any]:
        lp = self.log_dir / f"{tag}.log"
        run_cwd = (cwd or self.app_dir).resolve()
        eff_timeout_s = self._clamp_stage_timeout(timeout_s)
        # Primitive 1 (Physical Telemetry): inject concise real-time budget/CPU fuel gauge on compute-heavy stages.
        if tag.startswith(("stage2a", "stage2b")) and "[COMPUTE TELEMETRY:" not in prompt:
            rem_s = self._remaining_run_s()
            try:
                cpus = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else int(os.cpu_count() or 2)
            except OSError:
                cpus = int(os.cpu_count() or 2)
            cpus = max(1, cpus)
            parts: list[str] = []
            if rem_s is not None:
                parts.append(f"~{max(1, int(round(rem_s / 60.0)))}m remaining in run")
            if eff_timeout_s is not None:
                parts.append(f"stage cap ~{max(1, int(round(eff_timeout_s / 60.0)))}m")
            parts.append(f"{cpus} CPU cores")
            telemetry_hdr = (
                f"[COMPUTE TELEMETRY: {'; '.join(parts)}. Falsify cheaply before certifying expensively: "
                "verify mechanism/endpoint/scale behavior and test candidate repairs on a fast probe before "
                "launching a full multi-fold production sweep, reuse unchanged hypothesis posteriors, and "
                "parallelize independent folds via `v3.lib.calib.run_parallel()` when sweeps exceed ~10 min.]\n\n"
            )
            prompt = telemetry_hdr + prompt
        stage_env = dict(self._stage_extra_env)
        stage_env["V3_STAGE_TAG"] = tag
        if self._builder_runner is not None:
            kw: dict[str, Any] = {
                "tag": tag,
                "prompt": prompt,
                "resume": resume,
                "budget": budget,
                "timeout_s": eff_timeout_s,
            }
            if cwd is not None and accepts_kwarg(self._builder_runner, "cwd"):
                kw["cwd"] = run_cwd
            if accepts_kwarg(self._builder_runner, "extra_env"):
                kw["extra_env"] = stage_env
            if effort is not None and accepts_kwarg(self._builder_runner, "effort"):
                kw["effort"] = effort
            res = self._builder_runner(**kw)
        elif self.cfg.builder == "claude":
            cli_cap = self._resolve_cli_budget(budget)
            dis_tools = ("WebFetch", "WebSearch") if self._seal_active else None
            res = run_claude(
                prompt,
                model=self.cfg.builder_model,
                cwd=run_cwd,
                cfg_dir=cfg_dir_override or (self.state_dir / "claude_builder"),
                log_path=lp,
                resume=resume,
                read_only=False,
                max_budget_usd=cli_cap,
                timeout_s=eff_timeout_s,
                idle_timeout_s=self.cfg.idle_timeout_s,
                effort=effort,
                disallowed_tools=dis_tools,
                extra_env=stage_env,
            )
        else:
            res = run_codex(
                prompt,
                model=self.cfg.builder_model,
                fallback_model=self.cfg.critic_fallback_model if self.cfg.builder == "codex" else None,
                cwd=run_cwd,
                codex_home=cfg_dir_override or (self.state_dir / "codex_builder"),
                log_path=lp,
                resume=resume,
                read_only=False,
                timeout_s=eff_timeout_s,
                idle_timeout_s=self.cfg.idle_timeout_s,
                extra_env=stage_env,
            )
        self._record_stage(
            tag,
            res,
            role="builder",
            session_id=session_id,
            cumulative_session=(self.cfg.builder == "claude"),
        )
        if track_main_cap:
            c_val = _to_float_safe(res.get("cost_usd"))
            if c_val is not None and c_val > 0.0:
                if self.cfg.builder == "claude":
                    if res.get("cost_estimated"):
                        # P1-1 Fix: Timeout estimate is an incremental delta for this invocation; add to cumulative cap tracker
                        self._builder_cum_cost_usd = round(self._builder_cum_cost_usd + c_val, 4)
                    else:
                        self._builder_reported_cum_usd = max(self._builder_reported_cum_usd, c_val)
                        self._builder_cum_cost_usd = max(self._builder_reported_cum_usd, c_val)
                else:
                    self._builder_cum_cost_usd = round(self._builder_cum_cost_usd + c_val, 4)
        return res

    def _call_peer_builder(
        self,
        tag: str,
        prompt: str,
        *,
        cwd: Path,
        budget: float = 8.0,
        timeout_s: int | None = None,
        session_id: str = "consortium_B",
    ) -> dict[str, Any]:
        """Run an isolated opposite-family (critic-provider) builder thread with write access in `cwd`."""
        lp = self.log_dir / f"{tag}.log"
        run_cwd = cwd.resolve()
        peer_provider = self.cfg.critic
        eff_timeout_s = self._clamp_stage_timeout(timeout_s)
        stage_env = dict(self._stage_extra_env)
        stage_env["V3_STAGE_TAG"] = tag
        if self._peer_runner is not None:
            kw: dict[str, Any] = {"tag": tag, "prompt": prompt, "budget": budget, "timeout_s": eff_timeout_s}
            if accepts_kwarg(self._peer_runner, "cwd"):
                kw["cwd"] = run_cwd
            if accepts_kwarg(self._peer_runner, "extra_env"):
                kw["extra_env"] = stage_env
            res = self._peer_runner(**kw)
        elif self._builder_runner is not None:
            # Test safety: when only builder_runner is mocked, never shell out to live external CLIs
            kw = {"tag": tag, "prompt": prompt, "resume": False, "budget": budget, "timeout_s": eff_timeout_s}
            if accepts_kwarg(self._builder_runner, "cwd"):
                kw["cwd"] = run_cwd
            res = self._builder_runner(**kw)
        elif peer_provider == "codex":
            res = run_codex(
                prompt,
                model=self.cfg.critic_model,
                fallback_model=self.cfg.critic_fallback_model,
                cwd=run_cwd,
                codex_home=self.state_dir / f"codex_{session_id}",
                log_path=lp,
                resume=False,
                read_only=False,
                timeout_s=eff_timeout_s,
                idle_timeout_s=self.cfg.idle_timeout_s,
                extra_env=stage_env,
            )
        else:
            cli_cap = self._resolve_cli_budget(budget)
            dis_tools = ("WebFetch", "WebSearch") if self._seal_active else None
            res = run_claude(
                prompt,
                model=self.cfg.critic_model,
                cwd=run_cwd,
                cfg_dir=self.state_dir / f"claude_{session_id}",
                log_path=lp,
                resume=False,
                read_only=False,
                max_budget_usd=cli_cap,
                timeout_s=eff_timeout_s,
                idle_timeout_s=self.cfg.idle_timeout_s,
                disallowed_tools=dis_tools,
                extra_env=stage_env,
            )
        self._record_stage(
            tag,
            res,
            role="builder",
            session_id=session_id,
            cumulative_session=(peer_provider == "claude" and self._peer_runner is None and self._builder_runner is None),
        )
        return res

    def _call_critic(
        self,
        tag: str,
        prompt: str,
        *,
        images: list[str] | None = None,
        timeout_s: int | None = None,
        budget: float = 4.0,
        home_suffix: str = "",
    ) -> dict[str, Any]:
        lp = self.log_dir / f"{tag}.log"
        eff_timeout_s = self._clamp_stage_timeout(timeout_s, reserve_s=60, min_s=45)
        critic_idle = int(self.cfg.idle_timeout_s) if self.cfg.idle_timeout_s else None
        if self._critic_runner is not None:
            res = self._critic_runner(tag=tag, prompt=prompt, images=images or [], timeout_s=eff_timeout_s, budget=budget)
        elif self.cfg.critic == "codex":
            res = run_codex(
                prompt,
                model=self.cfg.critic_model,
                fallback_model=self.cfg.critic_fallback_model,
                cwd=self.app_dir,
                codex_home=self.state_dir / f"codex_critic{home_suffix}",
                log_path=lp,
                resume=False,
                read_only=True,
                images=images,
                timeout_s=eff_timeout_s,
                idle_timeout_s=critic_idle,
            )
        else:
            cli_cap = self._resolve_cli_budget(budget)
            res = run_claude(
                prompt,
                model=self.cfg.critic_model,
                cwd=self.app_dir,
                cfg_dir=self.state_dir / f"claude_critic{home_suffix}",
                log_path=lp,
                resume=False,
                read_only=True,
                max_budget_usd=cli_cap,
                timeout_s=eff_timeout_s,
                idle_timeout_s=critic_idle,
            )
        self._record_stage(
            tag,
            res,
            role="critic",
            session_id=f"critic_{tag}",
            cumulative_session=False,
        )
        return res

    def _run_guarded_critic(
        self,
        tag: str,
        prompt: str,
        *,
        stage_label: str,
        images: list[str] | None = None,
        budget: float = 4.0,
        home_suffix: str = "",
    ) -> tuple[dict[str, Any], bool, dict[str, str]]:
        """Run a read-only critic against a dedicated guard snapshot (never clobbering `self.snap_dir`)."""
        guard_snap = self.state_dir / "critic_guard_snapshot"
        self._save_snapshot(target_dir=guard_snap)
        before = self._hash_locked_files(include_publication=True)
        response = self._call_critic(tag, prompt, images=images, budget=budget, home_suffix=home_suffix)
        after = self._hash_locked_files(include_publication=True)
        changed = [k for k in before.keys() | after.keys() if before.get(k) != after.get(k)]
        if changed:
            response["read_only_mutations"] = sorted(set(response.get("read_only_mutations") or []) | set(changed))
        mutated = bool(self._handle_critic_mutations([(tag, response)], stage_label=stage_label, restore_from_snapshot=False))
        if mutated:
            self._restore_snapshot(source_dir=guard_snap, exact=True)
            after = self._hash_locked_files(include_publication=True)
        return response, mutated, after

    def _prepare_consortium_workspace(self, work_dir: Path) -> None:
        """Create an isolated prototype sandbox copying frozen Stage 1 inputs (zero cross-thread visibility)."""
        prepare_consortium_workspace(self.app_dir, work_dir)

    def _run_consortium_and_autopsy(
        self,
        instruction: str,
        *,
        is_deep: bool,
        budget_scale: float,
    ) -> tuple[Path, Path, dict[str, Any], dict[str, Any], int, bool]:
        """Execute Stage 1.5 -> Stage 2a-Parallel Charter A || B -> Bake-Off -> Multimodal Mechanism Autopsy."""
        return run_consortium_and_autopsy(self, instruction, is_deep=is_deep, budget_scale=budget_scale)

    def _resolve_cli_budget(self, stage_budget: float) -> float | None:
        """Return None (uncapped) by default so live Claude runs never abort on cumulative cap drift."""
        if self.cfg.max_budget_usd is not None:
            return float(self.cfg.max_budget_usd)
        if self.cfg.enforce_budget_caps:
            return float(stage_budget)
        return None

    def _run_verify(self, stage: str = "full") -> dict[str, Any]:
        if stage == "full" and self.cfg.enable_holdout_seal and not self._seal_active:
            self._seal_mgr.record_post_unlock_evaluation(label="verify_full")
        if self._verify_runner is not None:
            return self._verify_runner(app_dir=self.app_dir, stage=stage)
        eff_repro_tmo = int(self.cfg.repro_timeout_s)
        rem = self._remaining_run_s()
        if rem is not None:
            eff_repro_tmo = max(15, min(eff_repro_tmo, int(rem)))
        locked_dc = self._locked_contract_path()
        return verifier.verify_workspace(
            self.app_dir,
            stage=stage,
            run_repro=(stage == "full"),
            repro_timeout_s=eff_repro_tmo,
            extra_pythonpath=self.cfg.extra_pythonpath,
            sealed_preholdout=self._seal_active,
            forbidden_roots=[self.state_dir],
            locked_contract_path=locked_dc if locked_dc.is_file() else None,
            is_deep=(self.cfg.mode == "deep"),
        )

    def _recheck_findings(
        self, tag: str, phase: str, claims: dict[str, str], findings: list[dict[str, Any]],
        verification: dict[str, Any], *, stage: str, post_repair_round: bool = False,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        recheck: dict[str, Any] = {"verdict": "SKIPPED"}
        checked_files: dict[str, str] = {}
        remaining = self._remaining_run_s()
        ready = stage == "cal" or self._can_publish_with_caveats(verification)
        # Merge host-verified pivotal target failures into findings sent to recheck too (both Stage 2a.5 and Stage 4b!).
        merged_findings = list(findings)
        seen_rids = {f.get("review_id") for f in merged_findings if isinstance(f, dict)}
        for pf in claim_review.pivotal_target_findings(verification):
            if pf["review_id"] not in seen_rids:
                merged_findings.append(pf)
                seen_rids.add(pf["review_id"])
        claim_meta = self._active_claim_metadata()
        if merged_findings and ready and (remaining is None or remaining > 120):
            response, mutated, after = self._run_guarded_critic(
                tag,
                claim_review.recheck_prompt(
                    claims,
                    merged_findings,
                    phase,
                    verification=verification if (stage == "cal" or claim_review.pivotal_target_findings(verification)) else None,
                    claim_meta=claim_meta,
                    post_repair_round=post_repair_round,
                ),
                stage_label=tag,
                images=self._find_output_pngs(cal_only=stage == "cal")[:4],
                budget=2.0,
                home_suffix=f"_{tag}",
            )
            if mutated:
                verification = self._run_verify(stage=stage)
                recheck = {"verdict": "ERROR", "summary": "The reviewer modified protected artifacts."}
            else:
                recheck = _parse_critic_verdict(response, tag)
                checked_files = after
        return claim_review.assess_claims(
            claims, merged_findings, recheck, source=tag, artifact_hashes=checked_files,
            verification=verification, claim_meta=claim_meta,
        ), verification

    def _checkpoint_identity(self, name: str, instruction: str) -> dict[str, Any]:
        ledger = self._seal_mgr.load_ledger()
        return {
            "schema": 2,
            "version": __version__,
            "name": name,
            "instruction_sha256": hashlib.sha256(instruction.encode()).hexdigest(),
            "app_dir": str(self.app_dir),
            "mode": self.cfg.mode,
            "builder_provider": self.cfg.builder,
            "holdout_seal_enabled": self.cfg.enable_holdout_seal,
            "holdout_configured": bool(ledger.get("configured")),
            "vault_files": hash_tree_recursive(self._seal_mgr.vault_dir),
            "stripped_files": hash_tree_recursive(self._seal_mgr.stripped_cache_dir),
        }

    def _checkpoint(self, name: str, context: _RunContext, calibration: _CalibrationState) -> None:
        if self._ephemeral_state:
            return
        self._save_snapshot(self.state_dir / "checkpoints" / name, checkpoint={
            **self._checkpoint_identity(name, context.instruction),
            "calibration": asdict(calibration),
            "stages": self.stages,
            "critic_mutations": self._critic_mutations,
            "repair_progress": self._repair_progress_log,
            "g1_repair_status": self._g1_repair_status,
            "stage125_data_gate": self._stage125_summary,
        })
        self._last_checkpoint = name
        self._flush_partial_meta()

    def _resume(self, context: _RunContext, name: str) -> dict[str, Any]:
        snapshot = self.state_dir / "checkpoints" / name
        if not snapshot.is_dir():
            snapshot = snapshot.with_name(snapshot.name + ".old")
        record = json.loads((snapshot / "checkpoint.json").read_text(encoding="utf-8"))
        ledger = self._seal_mgr.load_ledger()
        expected = self._checkpoint_identity(name, context.instruction)
        differences = [key for key, value in expected.items() if record.get(key) != value]
        if differences:
            raise ValueError(f"Checkpoint provenance mismatch: {', '.join(differences)}")
        if name == "calibration_review" and ledger.get("ever_unlocked"):
            raise ValueError("Calibration review cannot be resumed after holdout unlock")
        if record.get("files") != self._hash_locked_files(snapshot, include_publication=True):
            raise ValueError("Checkpoint artifact hashes do not match")
        # Preserve interrupted post-checkpoint spend from any prior attempt before overwriting v3_run_meta.json.
        self._prior_attempt_stages = []
        self._prior_attempt_cost_usd = 0.0
        for meta_cand in (self.log_dir / "v3_run_meta.json", self.app_dir / "v3_run_meta.json"):
            if meta_cand.is_file() and not meta_cand.is_symlink():
                try:
                    prev_meta = json.loads(meta_cand.read_text(encoding="utf-8"))
                    if isinstance(prev_meta, dict):
                        prev_prior = prev_meta.get("prior_attempt_stages")
                        if isinstance(prev_prior, list):
                            self._prior_attempt_stages.extend(prev_prior)
                        prev_stages = prev_meta.get("stages")
                        ckpt_len = len(record.get("stages") or [])
                        if isinstance(prev_stages, list) and len(prev_stages) > ckpt_len:
                            self._prior_attempt_stages.extend(prev_stages[ckpt_len:])
                        if self._prior_attempt_stages:
                            self._prior_attempt_cost_usd = compute_exact_total_cost(
                                self._prior_attempt_stages, self.cfg.builder
                            )[2]
                        elif isinstance(prev_meta.get("prior_attempt_cost_usd"), (int, float)):
                            self._prior_attempt_cost_usd = float(prev_meta["prior_attempt_cost_usd"])
                        break
                except Exception:
                    pass
        calibration = _CalibrationState(**record["calibration"])
        # A resumed builder reconstructs context from disk and starts a separate billing session.
        calibration.session = f"builder_checkpoint_{name}_{time.time_ns()}"
        self._restore_snapshot(snapshot, exact=True)
        self._seal_active = bool(ledger.get("currently_sealed"))
        self.stages = record["stages"]
        self._critic_mutations = record["critic_mutations"]
        self._repair_progress_log = record["repair_progress"]
        self._g1_repair_status = record["g1_repair_status"]
        self._stage125_summary = dict(record.get("stage125_data_gate") or {})
        self._last_checkpoint = name
        self._flush_partial_meta()
        if name == "calibration_review":
            return self._review_calibration(context, calibration, fresh_session=True)
        # Re-run deterministic calibration verification on policy resume so updated Stage-2a gates cannot be bypassed.
        calibration.verification = self._run_verify(stage="cal")
        return self._run_policy(context, calibration, fresh_session=True)

    def _snapshot_cal_inputs(self) -> tuple[dict[str, str], str]:
        """Return `(model_py_hashes, calibration_json_sha256)` to detect interrupted runs leaving stale calibration."""
        model_hashes = hash_tree_recursive(self.app_dir / "model")
        cal_p = self.app_dir / "output" / "calibration.json"
        cal_hash = ""
        if cal_p.is_file() and not cal_p.is_symlink():
            try:
                cal_hash = hashlib.sha256(cal_p.read_bytes()).hexdigest()
            except OSError:
                cal_hash = ""
        return model_hashes, cal_hash

    def _resume_if_background_interrupted(
        self,
        stage_name: str,
        builder_res: dict[str, Any],
        pre_model_hashes: dict[str, str],
        pre_cal_hash: str,
        *,
        session_id: str,
        budget: float,
    ) -> dict[str, Any]:
        """Auto-resume once when a builder exits with rc!=0 (e.g., SIGTERM rc=143 killing a background bash job)
        or ends its turn while waiting on background work, leaving `output/calibration.json` stale after `model/` edits."""
        if builder_res.get("timed_out"):
            return builder_res
        post_model_hashes, post_cal_hash = self._snapshot_cal_inputs()
        cal_unchanged = bool(pre_cal_hash and post_cal_hash == pre_cal_hash)
        model_changed = post_model_hashes != pre_model_hashes
        rc_nonzero = int(builder_res.get("rc") or 0) != 0 and int(builder_res.get("turns") or 0) > 0
        final_low = str(builder_res.get("final_text") or "").lower()
        bg_phrase = any(
            tok in final_low
            for tok in (
                "still running in the background",
                "running in the background",
                "background process",
                "when they finish i'll",
                "when it finishes i'll",
            )
        )
        rem = self._remaining_run_s()
        if cal_unchanged and (rc_nonzero or (model_changed and bg_phrase)) and (rem is None or rem >= 300):
            print(
                f"[v3] {stage_name}: builder exited (rc={builder_res.get('rc')}) with stale output/calibration.json "
                f"after model/ edits; issuing 1 foreground resumption turn...",
                flush=True,
            )
            return self._call_builder(
                f"{stage_name}_fg_resume",
                "HEADLESS MODE INTERRUPTION DETECTED: Your previous turn ended while background shell processes "
                "were still running (in non-interactive mode, ending a turn terminates all background jobs!), "
                "leaving `output/calibration.json` UNCHANGED from before your `model/` edits.\n"
                "Do NOT use `run_in_background` or `&`. Run the revised calibration script SYNCHRONOUSLY in the "
                "foreground to completion right now, verify `output/calibration.json`, `output/calibration_fit.csv`, "
                "and calibration figures are freshly updated on disk, and only then write your final response.",
                resume=True,
                budget=budget,
                timeout_s=self._cal_stage_timeout(max_share_of_run=0.14, downstream_reserve_share=0.28),
                session_id=session_id,
            )
        return builder_res

    @staticmethod
    def _checkpoint_prompt(context: _RunContext, verification: dict[str, Any], prompt: str) -> str:
        return (
            "Continue from the restored workspace. Use the files on disk as the current state. "
            "The original commission and calibration verification are included below.\n\n"
            f"{context.instruction}\n\nCalibration verification:\n{json.dumps(verification, indent=2)}\n\n"
            + prompt
        )

    def run(self, instruction: str) -> dict[str, Any]:
        """Run complete Stage 1 -> 2a -> 2a.5 -> 2b -> 3 -> 4a -> 4b -> 5 pipeline."""
        if self.cfg.resume_from and (self._ephemeral_state or self.cfg.resume_from not in CHECKPOINTS):
            raise ValueError("Resume requires a persistent state directory and a known checkpoint")
        if self.cfg.prepared_intake and (self._ephemeral_state or not self.cfg.enable_holdout_seal):
            raise ValueError("Prepared intake requires a persistent state directory and holdout sealing")
        self.state_dir.mkdir(parents=True, mode=0o700, exist_ok=True)
        if not self._ephemeral_state and (
            self.state_dir == self.app_dir or self.app_dir in self.state_dir.parents
            or self.state_dir in self.app_dir.parents
            or self.state_dir == self.log_dir or self.log_dir in self.state_dir.parents
            or self.state_dir in self.log_dir.parents
        ):
            raise ValueError("Persistent state must be outside the workspace and separate from collected logs")
        self.app_dir.mkdir(parents=True, exist_ok=True)
        with (
            (self.state_dir / "v3_run.lock").open("a") as state_lock,
            (self.app_dir / ".v3_run.lock").open("a") as workspace_lock,
        ):
            try:
                for lock in (state_lock, workspace_lock):
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise RuntimeError("The v3 state directory or workspace is already in use") from exc
            if not self.cfg.resume_from and (
                (self.state_dir / "checkpoints").exists() or self._seal_mgr.ledger_path.exists()
            ):
                raise ValueError("Use a fresh state directory or explicitly resume an existing checkpoint")
            return self._run_locked(instruction)

    def _run_locked(self, instruction: str) -> dict[str, Any]:
        self.log_dir.mkdir(parents=True, exist_ok=True)
        for sub in ("data_collected", "model", "output"):
            path = self.app_dir / sub
            if path.is_symlink():
                raise ValueError(f"Workspace directory {sub} must not be a symlink")
            path.mkdir(parents=True, exist_ok=True)

        t_start = time.monotonic()
        is_deep = str(self.cfg.mode).lower() == "deep"
        budget_scale = 1.6 if is_deep else 1.0
        comp_mode = str(self.cfg.compute_mode or "auto").strip().lower()
        if self.cfg.compute_cap_core_hours is not None:
            cap_v = self.cfg.compute_cap_core_hours
            if isinstance(cap_v, bool) or not (math.isfinite(float(cap_v)) and float(cap_v) > 0.0):
                raise ValueError(f"compute_cap_core_hours must be finite and > 0, got {cap_v!r}")
        stage_env = dict(os.environ)
        stage_env["V3_COMPUTE_MODE"] = comp_mode
        if self.cfg.compute_cap_core_hours is not None:
            stage_env["MA_COMPUTE_MAX_CORE_HOURS"] = str(self.cfg.compute_cap_core_hours)
        comp_st = compute_status(mode=comp_mode, environ=stage_env)
        if comp_mode in ("coiled", "dask") and not comp_st["cloud_available"]:
            raise RuntimeError(
                f"compute_mode='{comp_mode}' requested, but MA_COMPUTE_SCHEDULER is not configured. "
                "Start/attach a cluster via cloud/run_cluster.py or cloud/vm_job.py, or run with --compute auto/local."
            )
        self._stage_extra_env = {"V3_COMPUTE_MODE": comp_mode}
        if self.cfg.compute_cap_core_hours is not None:
            self._stage_extra_env["MA_COMPUTE_MAX_CORE_HOURS"] = str(self.cfg.compute_cap_core_hours)
        cloud_addendum = CLOUD_BURST_ADDENDUM if comp_st["cloud_active"] else ""

        self._run_t0 = t_start
        self._run_deadline_mono = (
            t_start + float(self.cfg.run_deadline_s)
            if (self.cfg.run_deadline_s is not None and float(self.cfg.run_deadline_s) > 0)
            else None
        )
        self._final_meta_written = False
        self._critic_mutations = []
        self._repair_progress_log = []
        self._builder_cum_cost_usd = 0.0
        self._builder_reported_cum_usd = 0.0
        self._builder_last_cap_usd = 0.0
        self._publication_status = "pending"
        self._last_checkpoint = None
        self._stage125_summary = {}
        self._prior_attempt_stages = []
        self._prior_attempt_cost_usd = 0.0
        self.stages = []
        try:
            context = _RunContext(instruction, t_start, is_deep, budget_scale, comp_st, cloud_addendum)
            if self.cfg.resume_from:
                return self._resume(context, self.cfg.resume_from)
            return self._run_stages(context)
        finally:
            if not self._final_meta_written and (not self.cfg.resume_from or self._last_checkpoint):
                self._flush_partial_meta(status="interrupted")
            self._stage_extra_env = {}
            if self._ephemeral_state and self.state_dir.exists():
                shutil.rmtree(self.state_dir, ignore_errors=True)

    def _run_stage125_data_gate(
        self, instruction: str, *, is_deep: bool, budget_scale: float, s1_session: str,
    ) -> dict[str, Any]:
        """Stage 1.25: Pre-seal deterministic intake + dry-run holdout-seal check + cross-family data-sufficiency audit."""
        def _deterministic_intake() -> tuple[list[str], list[str], dict[str, Any], dict[str, Any]]:
            hard: list[str] = []
            warn: list[str] = []
            met: dict[str, Any] = {}
            has_manifest = (self.app_dir / "data_collected" / "manifest.json").is_file()
            contract_p = self.app_dir / "decision_contract.yaml"
            # In real runs always run full check_data_and_contract; in mocked unit tests run when manifest exists.
            if self._verify_runner is None or has_manifest:
                verifier.check_data_and_contract(self.app_dir, hard, warn, met)
            elif contract_p.is_file() and not contract_p.is_symlink():
                try:
                    import yaml as _yaml
                    cdoc = _yaml.safe_load(contract_p.read_text(encoding="utf-8"))
                    if isinstance(cdoc, dict):
                        hard.extend(verifier._evidence_contract_issues(cdoc))
                        hard.extend(verifier._pivotal_targets_contract_issues(cdoc))
                except Exception as exc:
                    hard.append(f"decision_contract.yaml parse error: {exc}")
            seal_dry = (
                self._seal_mgr.dry_run_seal_check()
                if self.cfg.enable_holdout_seal
                else {"configured": False, "predicted_seal_status": "disabled", "ok": True}
            )
            return hard, warn, met, seal_dry

        intake_hard, intake_warn, intake_met, seal_dry = _deterministic_intake()
        intake_payload = {
            "contract_and_data_hard_failures": intake_hard,
            "contract_and_data_warnings": intake_warn[:12],
            "metrics": intake_met,
            "seal_dry_run": seal_dry,
        }
        crit_obj: dict[str, Any] = {"verdict": "SKIPPED", "critical_issues": []}
        rem = self._remaining_run_s()
        if rem is None or rem > 300:
            crit_res, s125_mut, _ = self._run_guarded_critic(
                "stage125_data_sufficiency_critic",
                STAGE125_DATA_CRITIC_PROMPT.format(
                    instruction=instruction,
                    intake_json=json.dumps(intake_payload, indent=2),
                ),
                stage_label="stage125",
                budget=1.5,
                home_suffix="_s125_data",
            )
            if s125_mut:
                crit_obj = {"verdict": "ERROR", "summary": "Stage 1.25 critic mutated protected Stage-1 artifacts.", "critical_issues": []}
            else:
                crit_obj = _parse_critic_verdict(crit_res, "Stage 1.25 data sufficiency")

        high_issues = [
            it for it in (crit_obj.get("critical_issues") or [])
            if isinstance(it, dict) and str(it.get("severity") or "HIGH").upper() == "HIGH"
        ][:3]
        needs_topup = bool(
            intake_hard
            or not seal_dry.get("ok", True)
            or (str(crit_obj.get("verdict") or "").upper() == "REVISE" and high_issues)
        )
        topup_ran = False
        rem_top = self._remaining_run_s()
        if needs_topup and (rem_top is None or rem_top > 360):
            topup_ran = True
            gate_packet = {
                "contract_and_data_hard_failures": intake_hard,
                "seal_dry_run": seal_dry,
                "critic_summary": crit_obj.get("summary") or "",
                "critical_issues": high_issues,
            }
            self._call_builder(
                "stage125_data_topup",
                STAGE125_TOPUP_PROMPT.format(gate_json=json.dumps(gate_packet, indent=2)),
                resume=True,
                budget=self._builder_cap(9.0, budget_scale, min_headroom=3.5),
                session_id=s1_session,
                effort="medium",
            )
            intake_hard, intake_warn, intake_met, seal_dry = _deterministic_intake()

        summary = {
            "critic_verdict": crit_obj.get("verdict"),
            "n_high_issues": len(high_issues),
            "topup_ran": topup_ran,
            "post_gate_hard_failures": intake_hard,
            "post_gate_seal_dry_run": seal_dry,
        }
        try:
            (self.log_dir / "stage125_data_gate.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        except OSError:
            pass
        return summary

    def _run_stages(self, context: _RunContext) -> dict[str, Any]:
        instruction = context.instruction
        is_deep = context.is_deep
        budget_scale = context.budget_scale
        cloud_addendum = context.cloud_addendum
        self._builder_cum_cost_usd = 0.0
        self._builder_last_cap_usd = 0.0
        use_consortium = (
            bool(self.cfg.consortium_boxloop)
            if self.cfg.consortium_boxloop is not None
            else is_deep
        )
        s1_session = "builder_s1" if use_consortium else "builder_main"
        s2_session = "builder_s2" if use_consortium else "builder_main"

        # Prepared intake accepts a host-staged contract and inputs before any agent runs.
        if self.cfg.prepared_intake:
            if any(any((self.app_dir / sub).iterdir()) for sub in ("model", "output")):
                raise ValueError("Prepared intake requires empty model and output directories")
            hard: list[str] = []
            verifier.check_data_and_contract(self.app_dir, hard, [], {})
            if hard:
                raise ValueError("Prepared intake validation failed: " + "; ".join(hard))
        else:
            s1_prompt = STAGE1_PROMPT.format(instruction=instruction, app_dir=str(self.app_dir))
            if is_deep:
                s1_prompt += DEEP_STAGE1_ADDENDUM
            self._call_builder(
                "stage1_acquire_eda",
                s1_prompt,
                resume=False,
                budget=self._builder_cap(6.0, budget_scale, min_headroom=4.0),
                session_id=s1_session,
            )
            if self.cfg.enable_stage125_gate:
                self._stage125_summary = self._run_stage125_data_gate(
                    instruction, is_deep=is_deep, budget_scale=budget_scale, s1_session=s1_session,
                )

        # Freeze Stage-1/1.25 intake contract in host state before Stage 2a begins (prevents post-intake tolerance weakening).
        self._lock_intake_contract()
        # v3.5.2 Transactional Host-Managed Pre-Holdout Seal (if declared in decision_contract.yaml)
        primary_claims = claim_review.read_primary_claims(self.app_dir / "decision_contract.yaml")
        self._seal_active = False
        self._g1_repair_status = "not_needed"
        self._publication_status = "pending"
        if self.cfg.enable_holdout_seal:
            seal_led = self._seal_mgr.seal_from_contract(before_agent_access=self.cfg.prepared_intake)
            if self.cfg.prepared_intake and seal_led.get("seal_status") != "sealed":
                raise ValueError(f"Prepared intake requires a complete holdout seal, got {seal_led.get('seal_status')}")
            self._seal_active = bool(seal_led.get("currently_sealed"))
            if self._seal_active and not use_consortium:
                # Fresh builder session so Stage 2a never carries Stage 1 EDA holdout values in memory!
                s2_session = "builder_s2_sealed"
                self._builder_cum_cost_usd = 0.0
                self._builder_reported_cum_usd = 0.0
                self._builder_last_cap_usd = 0.0

        # Optional Stage 1.5 + Stage 2a-Parallel Consortium & Multimodal Mechanism Autopsy (v3.4)
        phys_crit_obj: dict[str, Any] = {"verdict": "SKIPPED"}
        consortium_bakeoff: dict[str, Any] | None = None
        autopsy_bytes = 0
        consortium_b_fallback_used = False
        s2a_core = STAGE2A_PROMPT + (DEEP_STAGE2A_ADDENDUM if is_deep else "") + cloud_addendum
        if use_consortium:
            (
                work_a,
                work_b,
                phys_crit_obj,
                consortium_bakeoff,
                autopsy_bytes,
                consortium_b_fallback_used,
            ) = self._run_consortium_and_autopsy(
                instruction,
                is_deep=is_deep,
                budget_scale=budget_scale,
            )
            # Start a FRESH context session (resume=False) for Adversarial Box's Loop Model v2
            # so Model v2 has zero sunk-cost anchoring to Stage 1 chatter or Team A's prototype!
            self._builder_cum_cost_usd = 0.0
            self._builder_reported_cum_usd = 0.0
            self._builder_last_cap_usd = 0.0
            s2a_prompt = STAGE2A_BOXLOOP_V2_PROMPT.format(
                app_dir=str(self.app_dir),
                instruction=instruction,
                work_a_dir=str(work_a),
                work_b_dir=str(work_b),
                stage2a_core_requirements=s2a_core,
            )
            s2a_resume = False
        else:
            s2a_prompt = s2a_core
            s2a_resume = not self._seal_active
            if self._seal_active:
                s2a_prompt = (
                    "[HOST PRE-HOLDOUT SEAL ACTIVE: Holdout rows/columns have been stripped from `data_collected/` "
                    "for Stage 2a. Fit and validate strictly on pre-holdout data (rolling-origin / external benchmarks). "
                    "Holdout will be unlocked once at Stage 2b after your model is frozen.]\n\n"
                    + s2a_prompt
                )
            if self.cfg.prepared_intake:
                s2a_prompt = instruction + "\n\n" + s2a_prompt

        # Stage 2a: Mechanistic Model(s) (or Box's Loop Model v2) + Calibration + Identifiability + Trial Replay + Plot
        s2a_res = self._call_builder(
            "stage2a_model_calibrate",
            s2a_prompt,
            resume=s2a_resume,
            budget=self._builder_cap(13.0, budget_scale, min_headroom=6.0),
            timeout_s=self._cal_stage_timeout(max_share_of_run=0.25, downstream_reserve_share=0.35),
            session_id=s2_session,
        )
        cal_rep = self._run_verify(stage="cal")
        prev_cal_timed_out = bool(s2a_res.get("timed_out"))
        cal_best_snap = self.state_dir / "cal_best_snapshot"
        cal_best_score = self._score_workspace_state(cal_rep)
        cal_stop_reason = "verified_ok" if cal_rep.get("ok") else "not_run"
        if not cal_rep.get("ok"):
            self._save_snapshot(target_dir=cal_best_snap)
        max_cal = max(0, int(self.cfg.max_cal_repairs))
        for cal_i in range(1, max_cal + 1):
            if cal_rep.get("ok"):
                cal_stop_reason = "verified_ok"
                break
            rem_run = self._remaining_run_s()
            cal_reserve_s = (
                max(600.0, float(self.cfg.run_deadline_s) * 0.28)
                if (self.cfg.run_deadline_s is not None and self.cfg.run_deadline_s >= 3600)
                else 600.0
            )
            if rem_run is not None and rem_run < cal_reserve_s:
                cal_stop_reason = "run_deadline_reserve"
                break
            cal_fix_prompt = STAGE2A_REPAIR_PROMPT.format(verify_json=json.dumps(cal_rep, indent=2))
            if prev_cal_timed_out:
                cal_fix_prompt = (
                    "IMPORTANT CONTINUATION HANDOFF: Your previous Stage-2a pass stopped mid-flight after editing "
                    "files on disk. Inspect the edits you ALREADY made in `model/` first and run the calibration "
                    "script cleanly rather than starting a fresh redesign!\n\n"
                    + cal_fix_prompt
                )
            cal_res = self._call_builder(
                f"stage2a_cal_repair_{cal_i}",
                cal_fix_prompt,
                resume=True,
                budget=self._builder_cap(15.0 + 2.5 * cal_i, budget_scale, min_headroom=4.0),
                timeout_s=self._cal_stage_timeout(max_share_of_run=0.16, downstream_reserve_share=0.32),
                session_id=s2_session,
            )
            prev_cal_timed_out = bool(cal_res.get("timed_out"))
            cal_rep = self._run_verify(stage="cal")
            curr_cal_score = self._score_workspace_state(cal_rep)
            if cal_rep.get("ok"):
                cal_best_score = curr_cal_score
                self._save_snapshot(target_dir=cal_best_snap)
                cal_stop_reason = "verified_ok"
                self._repair_progress_log.append(
                    {"loop": "stage2a_cal", "iter": cal_i, "action": "stop_done", "reason": "verified_ok", "score": curr_cal_score}
                )
                break
            if prev_cal_timed_out:
                # Allow continuation handoff pass when interrupted mid-edit rather than triggering diminishing-returns early
                self._repair_progress_log.append(
                    {"loop": "stage2a_cal", "iter": cal_i, "action": "continue_handoff", "reason": cal_res.get("timeout_reason") or "timed_out", "score": curr_cal_score}
                )
                cal_stop_reason = "max_repairs_after_timeout"
                continue
            action, reason = evaluate_repair_progress(
                cal_best_score, curr_cal_score, rel_tol=self.cfg.diminishing_returns_rel_tol
            )
            self._repair_progress_log.append(
                {"loop": "stage2a_cal", "iter": cal_i, "action": action, "reason": reason, "score": curr_cal_score}
            )
            if action == "continue_improved":
                cal_best_score = curr_cal_score
                self._save_snapshot(target_dir=cal_best_snap)
                cal_stop_reason = "max_repairs_reached"
            elif action == "rollback_stop":
                self._restore_snapshot(source_dir=cal_best_snap)
                cal_rep = self._run_verify(stage="cal")
                cal_stop_reason = f"regressed_rolled_back:{reason}"
                break
            else:
                cal_stop_reason = f"diminishing_returns:{reason}"
                break

        # v3.5.2 Targeted Cross-Family Pre-Holdout Structural Autopsy -> G1 Fresh-Session Repair
        cal_hfs = list(cal_rep.get("hard_failures") or [])
        cal_codes = set(
            cal_rep.get("hard_codes")
            if isinstance(cal_rep.get("hard_codes"), list) and len(cal_rep.get("hard_codes") or []) == len(cal_hfs)
            else [verifier.classify_hard_failure_code(h) for h in cal_hfs]
        )
        rem_for_g1 = self._remaining_run_s()
        if (
            self.cfg.enable_g1_structural_autopsy
            and not cal_rep.get("ok")
            and bool(cal_codes & verifier.STRUCTURAL_REPAIR_CODES)
            and (rem_for_g1 is None or rem_for_g1 >= 2400)
        ):
            # Ensure pre-G1 snapshot exists so a regressive G1 attempt can roll back cleanly!
            if not cal_best_snap.is_dir():
                self._save_snapshot(target_dir=cal_best_snap)
            g1_autopsy_res, _, _ = self._run_guarded_critic(
                "stage2a_g1_structural_autopsy",
                STAGE2A_G1_AUTOPSY_PROMPT.format(
                    instruction=instruction,
                    verify_json=json.dumps(cal_rep, indent=2),
                ),
                stage_label="stage2a_g1_autopsy",
                images=self._find_output_pngs(cal_only=True),
                budget=2.5,
                home_suffix="_g1_autopsy",
            )
            g1_md = (g1_autopsy_res.get("final_text") or "").strip() or (
                "Resolve every structural, convergence, discretization, or coupling hard failure in model/."
            )
            (self.log_dir / "stage2a_g1_structural_autopsy.md").write_text(g1_md + "\n", encoding="utf-8")
            # Fresh session for G1 repair, and advance s2_session so Stage 2b resumes the repaired context!
            s2_session = f"{s2_session}_g1"
            self._builder_cum_cost_usd = 0.0
            self._builder_reported_cum_usd = 0.0
            self._builder_last_cap_usd = 0.0
            pre_g1_codes = list(cal_rep.get("hard_codes") or [verifier.classify_hard_failure_code(m) for m in (cal_rep.get("hard_failures") or [])])
            pre_g1_model, pre_g1_cal = self._snapshot_cal_inputs()
            g1_budget = self._builder_cap(16.0, budget_scale, min_headroom=6.0)
            g1_res = self._call_builder(
                "stage2a_g1_structural_repair",
                STAGE2A_G1_REPAIR_PROMPT.format(
                    app_dir=str(self.app_dir),
                    verify_json=json.dumps(cal_rep, indent=2),
                    autopsy_md=g1_md,
                ),
                resume=False,
                budget=g1_budget,
                timeout_s=self._cal_stage_timeout(max_share_of_run=0.18, downstream_reserve_share=0.30),
                session_id=s2_session,
            )
            g1_res = self._resume_if_background_interrupted(
                "stage2a_g1_structural_repair", g1_res, pre_g1_model, pre_g1_cal,
                session_id=s2_session, budget=g1_budget,
            )
            prev_cal_timed_out = bool(g1_res.get("timed_out"))
            cal_rep = self._run_verify(stage="cal")
            curr_g1_score = self._score_workspace_state(cal_rep)
            curr_g1_codes = list(cal_rep.get("hard_codes") or [verifier.classify_hard_failure_code(m) for m in (cal_rep.get("hard_failures") or [])])
            if cal_rep.get("ok"):
                cal_best_score = curr_g1_score
                cal_stop_reason = "g1_structural_resolved"
                self._g1_repair_status = "resolved"
                self._save_snapshot(target_dir=cal_best_snap)
            else:
                g1_action, g1_reason = evaluate_repair_progress(
                    cal_best_score,
                    curr_g1_score,
                    rel_tol=self.cfg.diminishing_returns_rel_tol,
                    prev_hard_codes=pre_g1_codes,
                    curr_hard_codes=curr_g1_codes,
                    allow_structural_wape_tradeoff=True,
                )
                self._repair_progress_log.append(
                    {"loop": "stage2a_g1_structural", "iter": 1, "action": g1_action, "reason": g1_reason, "score": curr_g1_score}
                )
                self._record_decision(
                    "stage2a_g1_structural", g1_action, reason=g1_reason,
                    inputs={"prev_score": cal_best_score, "prev_hard_codes": pre_g1_codes},
                    candidate={"curr_score": curr_g1_score, "curr_hard_codes": curr_g1_codes},
                )
                if g1_action == "rollback_stop":
                    self._restore_snapshot(source_dir=cal_best_snap)
                    cal_rep = self._run_verify(stage="cal")
                    self._g1_repair_status = f"regressed_rolled_back:{g1_reason}"
                else:
                    if g1_action == "continue_improved":
                        cal_best_score = curr_g1_score
                        self._save_snapshot(target_dir=cal_best_snap)
                    self._g1_repair_status = "residual_failures"

        calibration = _CalibrationState(
            verification=cal_rep, stop_reason=cal_stop_reason, timed_out=prev_cal_timed_out,
            session=s2_session, claims=primary_claims,
            consortium={
                "consortium_enabled": use_consortium,
                "consortium_b_fallback_used": consortium_b_fallback_used,
                "physics_critic_verdict": phys_crit_obj.get("verdict"),
                "consortium_autopsy_bytes": autopsy_bytes,
                "consortium_bakeoff": consortium_bakeoff,
            },
        )
        self._checkpoint("calibration_review", context, calibration)
        return self._review_calibration(context, calibration, fresh_session=False)

    def _review_calibration(
        self, context: _RunContext, calibration: _CalibrationState, *, fresh_session: bool,
    ) -> dict[str, Any]:
        instruction = context.instruction
        is_deep = context.is_deep
        budget_scale = context.budget_scale
        cal_rep = calibration.verification
        claim_scope_prompt = claim_review.scope_prompt(calibration.claims, claim_meta=self._active_claim_metadata())
        review_start_cost = compute_exact_total_cost(self.stages, self.cfg.builder)[2]

        # Stage 2a.5 (P1 Fix #5): Parallel Dual Pre-Policy Gate (Visual-Cal + Mechanistic/Benchmark)
        guard_snap_2a5 = self.state_dir / "critic_guard_snapshot"
        self._save_snapshot(target_dir=guard_snap_2a5)
        cal_imgs = self._find_output_pngs(cal_only=True)
        cal_vjson = json.dumps(cal_rep, indent=2)
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
            f_vis = ex.submit(
                self._call_critic,
                "stage2a_visual_cal_critic",
                CAL_VISUAL_CRITIC_PROMPT.format(instruction=instruction, verify_json=cal_vjson) + claim_scope_prompt,
                images=cal_imgs,
                budget=2.0,
                home_suffix="_cal_vis",
            )
            f_mech = (
                ex.submit(
                    self._call_critic,
                    "stage2a5_mech_benchmark_critic",
                    STAGE2A_MECH_CRITIC_PROMPT.format(instruction=instruction, verify_json=cal_vjson)
                    + (DEEP_STAGE2A5_ADDENDUM if is_deep else "") + claim_scope_prompt,
                    images=[],
                    budget=2.5 if is_deep else 2.0,
                    home_suffix="_cal_mech",
                )
                if self.cfg.enable_stage2a5_mech_gate
                else None
            )
            cal_vis_res = f_vis.result()
            cal_mech_res = f_mech.result() if f_mech is not None else {"final_text": ""}

        if self._handle_critic_mutations(
            [("stage2a_visual_cal_critic", cal_vis_res), ("stage2a5_mech_benchmark_critic", cal_mech_res)],
            stage_label="stage2a5",
            restore_from_snapshot=False,
        ):
            self._restore_snapshot(source_dir=guard_snap_2a5, exact=True)
            cal_rep = self._run_verify(stage="cal")

        cal_vis_obj = _parse_critic_verdict(cal_vis_res, "cal_visual")
        cal_mech_obj = (
            _parse_critic_verdict(cal_mech_res, "cal_mech")
            if self.cfg.enable_stage2a5_mech_gate
            else {"verdict": "SKIPPED", "summary": "Stage 2a.5 mech gate disabled", "critical_issues": []}
        )
        pre_policy_high: list[dict[str, Any]] = []
        for src_tag, obj, cap in (("visual", cal_vis_obj, 2), ("mech", cal_mech_obj, 2)):
            added = 0
            for it in (obj.get("critical_issues") or []):
                if isinstance(it, dict) and str(it.get("severity") or "HIGH").upper() == "HIGH" and added < cap:
                    pre_policy_high.append({**it, "pre_policy_gate": src_tag})
                    added += 1

        (self.app_dir / "cal_pre_policy_critique.json").write_text(
            json.dumps({"visual": cal_vis_obj, "mechanistic": cal_mech_obj, "merged_high": pre_policy_high}, indent=2),
            encoding="utf-8",
        )
        need_pre_repair = bool(
            pre_policy_high
            and (
                str(cal_vis_obj.get("verdict") or "").upper() == "REVISE"
                or str(cal_mech_obj.get("verdict") or "").upper() == "REVISE"
            )
        )
        if need_pre_repair:
            pre_prompt = STAGE2A_REPAIR_PROMPT.format(
                verify_json=json.dumps({
                    "visual_summary": cal_vis_obj.get("summary"),
                    "mechanistic_summary": cal_mech_obj.get("summary"),
                    "critical_issues": pre_policy_high[:4],
                }, indent=2)
            )
            if calibration.timed_out:
                pre_prompt = (
                    "IMPORTANT CONTINUATION HANDOFF: An earlier calibration pass stopped mid-flight. "
                    "Inspect existing `model/` edits first and cap this repair at <= 2 focused edit-run cycles.\n\n"
                    + pre_prompt
                )
            pre_res = self._call_builder(
                "stage2a5_pre_policy_repair",
                self._checkpoint_prompt(context, cal_rep, pre_prompt) if fresh_session else pre_prompt,
                resume=not fresh_session,
                budget=self._builder_cap(22.0, budget_scale, min_headroom=5.0),
                timeout_s=self._cal_stage_timeout(max_share_of_run=0.16, downstream_reserve_share=0.30),
                session_id=calibration.session,
            )
            fresh_session = False
            calibration.timed_out = bool(pre_res.get("timed_out"))
            cal_rep = self._run_verify(stage="cal")

        pre_findings = [
            issue
            for source, critique in (("pre_policy_visual", cal_vis_obj), ("pre_policy_mechanistic", cal_mech_obj))
            for issue in claim_review.high_findings(source, critique)
        ]
        # Fail closed when a pre-policy specialist critic errored out so claims are never certified unreviewed.
        for source, critique in (("pre_policy_visual", cal_vis_obj), ("pre_policy_mechanistic", cal_mech_obj)):
            if str(critique.get("verdict") or "").upper() == "ERROR":
                pre_findings.append({
                    "review_id": f"{source}:error",
                    "review_source": source,
                    "severity": "HIGH",
                    "claim": f"Pre-policy specialist critic '{source}' unavailable (ERROR); calibration review incomplete.",
                    "scope_known": False,
                    "decision_impact": "non_pivotal",
                    "root_cause": "review_unavailable",
                })
        # Merge host-verified deterministic pivotal calibration target failures directly into pre-policy review.
        existing_rids = {f["review_id"] for f in pre_findings}
        for pf in claim_review.pivotal_target_findings(cal_rep):
            if pf["review_id"] not in existing_rids:
                pre_findings.append(pf)
                existing_rids.add(pf["review_id"])
        if not pre_findings and not cal_rep.get("ok"):
            pre_findings = claim_review.high_findings("calibration_verifier", {
                "verdict": "REVISE",
                "summary": "Calibration verification failed and needs a finding-specific diagnosis.",
            })
        pre_review, cal_rep = self._recheck_findings(
            "stage2a5_finding_recheck", "pre-policy calibration", calibration.claims, pre_findings, cal_rep, stage="cal",
        )
        actionable = [item for item in pre_review["findings"] if item.get("recheck_repair")][:2]
        # v3.6 P2-1: Avoid redundant middle Stage 2a.5 repair pass ONLY when pre_policy_repair already ran,
        # the backtrack stage actually has deadline eligibility (>600s), AND every actionable finding is in
        # the actual backtrack packet (first 3 open pivotal fixable items).
        consolidate_2a5 = (
            self.cfg.consolidate_stage2a5_repairs
            if self.cfg.consolidate_stage2a5_repairs is not None
            else is_deep
        )
        open_pivotal_preview = [
            item for item in (pre_review.get("findings") or [])
            if item.get("status") == "open"
            and claim_review.is_pivotal_impact(item.get("decision_impact"))
            and item.get("root_cause") == "fixable_formulation_or_data"
        ]
        bt_packet_ids = {item["review_id"] for item in open_pivotal_preview[:3]}
        remaining = self._remaining_run_s()
        will_run_backtrack = bool(bt_packet_ids) and (remaining is None or remaining > 600)
        skip_redundant_middle = bool(
            consolidate_2a5
            and need_pre_repair
            and actionable
            and will_run_backtrack
            and all(item.get("review_id") in bt_packet_ids for item in actionable)
        )
        if skip_redundant_middle:
            self._repair_progress_log.append({
                "loop": "stage2a5_finding_repair",
                "iter": 0,
                "action": "consolidated_to_pivotal_backtrack",
                "reason": "pre_policy_repair_already_ran_all_actionable_in_backtrack_packet",
                "findings": sorted(item["review_id"] for item in actionable),
            })
        if actionable and not skip_redundant_middle and (remaining is None or remaining > 480):
            self._save_snapshot(self.state_dir / "pre_policy_retry_base")
            retry_prompt = STAGE2A_REPAIR_PROMPT.format(verify_json=json.dumps(actionable, indent=2))
            pre_fr_model, pre_fr_cal = self._snapshot_cal_inputs()
            fr_budget = self._builder_cap(24.0, budget_scale, min_headroom=5.0)
            fr_res = self._call_builder(
                "stage2a5_finding_repair",
                self._checkpoint_prompt(context, cal_rep, retry_prompt) if fresh_session else retry_prompt,
                resume=not fresh_session,
                budget=fr_budget,
                timeout_s=self._cal_stage_timeout(max_share_of_run=0.15, downstream_reserve_share=0.30),
                session_id=calibration.session,
            )
            self._resume_if_background_interrupted(
                "stage2a5_finding_repair", fr_res, pre_fr_model, pre_fr_cal,
                session_id=calibration.session, budget=fr_budget,
            )
            fresh_session = False
            retry_cal = self._run_verify(stage="cal")
            retry_review, retry_rep = self._recheck_findings(
                "stage2a5_finding_recheck_retry", "pre-policy calibration", calibration.claims,
                pre_review["findings"], retry_cal, stage="cal", post_repair_round=True,
            )
            previous_res = {item["review_id"] for item in pre_review["findings"] if item["status"] == "resolved"}
            current_res = {item["review_id"] for item in retry_review["findings"] if item["status"] == "resolved"}
            previous_settled = {
                item["review_id"] for item in pre_review["findings"] if item["status"] in ("resolved", "evidence_limited")
            }
            current_settled = {
                item["review_id"] for item in retry_review["findings"] if item["status"] in ("resolved", "evidence_limited")
            }
            targeted = {item["review_id"] for item in actionable}
            # Allow acceptance when generic calibration is ok (or strictly fewer hard failures), previously resolved
            # items stay resolved, and at least one targeted open finding settled (resolved OR proved evidence_limited).
            prev_hards = len(cal_rep.get("hard_failures") or [])
            retry_hards = len(retry_rep.get("hard_failures") or [])
            accepted = bool(
                (retry_rep.get("ok") or retry_hards < prev_hards)
                and previous_res <= current_res
                and bool((targeted & current_settled) - previous_settled)
            )
            self._repair_progress_log.append({
                "loop": "stage2a5_finding_repair", "iter": 1,
                "action": "keep" if accepted else "rollback_stop",
                "reason": "finding_resolved" if accepted else "no_verified_target_closure",
                "findings": sorted(targeted),
            })
            self._record_decision(
                "stage2a5_finding_repair", "keep" if accepted else "rollback_stop",
                reason="finding_resolved" if accepted else "no_verified_target_closure",
                inputs={"targeted": sorted(targeted), "prev_hards": prev_hards, "prev_settled": sorted(previous_settled)},
                candidate={"retry_ok": bool(retry_rep.get("ok")), "retry_hards": retry_hards, "curr_settled": sorted(current_settled)},
            )
            if accepted:
                pre_review, cal_rep = retry_review, retry_rep
            else:
                self._restore_snapshot(self.state_dir / "pre_policy_retry_base", exact=True)
                cal_rep = self._run_verify(stage="cal")
                # Force fresh builder context on next stage so the builder does not assume rolled-back edits remain on disk.
                fresh_session = True

        # Dedicated pre-holdout structural / observation-operator / anchoring backtrack when pivotal fixable issues stay open.
        open_pivotal_items = [
            item for item in (pre_review.get("findings") or [])
            if item.get("status") == "open"
            and claim_review.is_pivotal_impact(item.get("decision_impact"))
            and item.get("root_cause") == "fixable_formulation_or_data"
        ]
        remaining_bt = self._remaining_run_s()
        if open_pivotal_items and (remaining_bt is None or remaining_bt > 600):
            self._save_snapshot(self.state_dir / "pre_policy_backtrack_base")
            bt_packet = {
                "open_pivotal_findings": open_pivotal_items[:3],
                "pivotal_target_results": (cal_rep.get("metrics") or {}).get("pivotal_target_results") or [],
                "calibration_hard_failures": cal_rep.get("hard_failures") or [],
            }
            bt_prompt = STAGE2A5_PIVOTAL_BACKTRACK_PROMPT.format(pivotal_json=json.dumps(bt_packet, indent=2))
            pre_bt_model, pre_bt_cal = self._snapshot_cal_inputs()
            bt_session = f"{calibration.session}_bt"
            bt_budget = self._builder_cap(26.0, budget_scale, min_headroom=5.0)
            bt_res = self._call_builder(
                "stage2a5_pivotal_backtrack",
                self._checkpoint_prompt(context, cal_rep, bt_prompt),
                resume=False,
                budget=bt_budget,
                timeout_s=self._cal_stage_timeout(max_share_of_run=0.16, downstream_reserve_share=0.28),
                session_id=bt_session,
            )
            self._resume_if_background_interrupted(
                "stage2a5_pivotal_backtrack", bt_res, pre_bt_model, pre_bt_cal,
                session_id=bt_session, budget=bt_budget,
            )
            bt_cal = self._run_verify(stage="cal")
            bt_review, bt_rep = self._recheck_findings(
                "stage2a5_pivotal_backtrack_recheck", "pre-policy calibration", calibration.claims,
                pre_review["findings"], bt_cal, stage="cal", post_repair_round=True,
            )
            prev_open_piv = set(pre_review.get("open_pivotal_fixable") or [])
            new_open_piv = set(bt_review.get("open_pivotal_fixable") or [])
            prev_blocked_claims = set(pre_review.get("pivotal_blocked_claims") or [])
            new_blocked_claims = set(bt_review.get("pivotal_blocked_claims") or [])
            prev_res_ids = {item["review_id"] for item in pre_review["findings"] if item["status"] == "resolved"}
            new_res_ids = {item["review_id"] for item in bt_review["findings"] if item["status"] == "resolved"}
            prev_hards_bt = len(cal_rep.get("hard_failures") or [])
            new_hards_bt = len(bt_rep.get("hard_failures") or [])
            prior_closed = prev_open_piv - new_open_piv
            newly_added_ids = new_open_piv - prev_open_piv
            new_dir_added = {
                item.get("review_id")
                for item in (bt_review.get("findings") or [])
                if item.get("review_id") in newly_added_ids
                and str(item.get("decision_impact") or "").strip().lower() in ("pivotal", "pivotal_direction")
            }
            prior_dir_closed = {
                item.get("review_id")
                for item in (pre_review.get("findings") or [])
                if item.get("review_id") in prior_closed
                and str(item.get("decision_impact") or "").strip().lower() in ("pivotal", "pivotal_direction")
            }
            # Accept backtrack when technical hard failures did not regress, resolved items stayed resolved, AND:
            #  (a) open pivotal set strictly shrank, OR
            #  (b) open pivotal set did not grow and blocked claims strictly shrank, OR
            #  (c) targeted prior pivotal item(s) closed and EITHER total open pivotal count dropped,
            #      blocked claims dropped, OR a prior pivotal_direction blocker closed without introducing a new pivotal_direction blocker!
            bt_progress = bool(
                new_open_piv < prev_open_piv
                or (new_open_piv <= prev_open_piv and new_blocked_claims < prev_blocked_claims)
                or (
                    prior_closed
                    and len(new_open_piv) <= len(prev_open_piv)
                    and (
                        len(new_open_piv) < len(prev_open_piv)
                        or len(new_blocked_claims) < len(prev_blocked_claims)
                        or (bool(prior_dir_closed) and not new_dir_added)
                    )
                )
            )
            bt_accepted = bool(
                (bt_rep.get("ok") or new_hards_bt <= prev_hards_bt)
                and prev_res_ids <= new_res_ids
                and bt_progress
            )
            self._repair_progress_log.append({
                "loop": "stage2a5_pivotal_backtrack", "iter": 1,
                "action": "keep" if bt_accepted else "rollback_stop",
                "reason": "pivotal_issue_resolved_or_bounded" if bt_accepted else "pivotal_issue_remained_open",
                "before_open_pivotal": sorted(prev_open_piv),
                "after_open_pivotal": sorted(new_open_piv),
            })
            self._record_decision(
                "stage2a5_pivotal_backtrack", "keep" if bt_accepted else "rollback_stop",
                reason="pivotal_issue_resolved_or_bounded" if bt_accepted else "pivotal_issue_remained_open",
                inputs={"before_open_pivotal": sorted(prev_open_piv), "before_blocked_claims": sorted(prev_blocked_claims), "prev_hards": prev_hards_bt},
                candidate={
                    "after_open_pivotal": sorted(new_open_piv),
                    "after_blocked_claims": sorted(new_blocked_claims),
                    "evidence_limited_ids": list(bt_review.get("evidence_limited_ids") or []),
                    "new_hards": new_hards_bt,
                    "bt_score": self._score_workspace_state(bt_rep),
                },
            )
            if bt_accepted:
                pre_review, cal_rep = bt_review, bt_rep
                fresh_session = True
            else:
                self._restore_snapshot(self.state_dir / "pre_policy_backtrack_base", exact=True)
                cal_rep = self._run_verify(stage="cal")
                fresh_session = True

        (self.log_dir / "pre_policy_claim_review.json").write_text(json.dumps(pre_review, indent=2), encoding="utf-8")
        calibration.verification = cal_rep
        calibration.review = pre_review
        calibration.visual_verdict = cal_vis_obj.get("verdict")
        calibration.mechanistic_verdict = cal_mech_obj.get("verdict")
        calibration.n_high = len(pre_policy_high)
        calibration.review_cost_usd = round(compute_exact_total_cost(self.stages, self.cfg.builder)[2] - review_start_cost, 4)
        claim_meta = self._active_claim_metadata()
        policy_admitted, gate_reason_preview = self._policy_gate_decision(
            cal_rep, pre_review, calibration.claims, claim_meta=claim_meta,
        )
        self._record_decision(
            "policy_gate", "admit" if policy_admitted else "block", reason=gate_reason_preview,
            inputs={
                "cal_ok": bool(cal_rep.get("ok")),
                "hard_codes": list(cal_rep.get("hard_codes") or []),
                "open_pivotal_fixable": list(pre_review.get("open_pivotal_fixable") or []),
                "evidence_limited_ids": list(pre_review.get("evidence_limited_ids") or []),
                "pivotal_blocked_claims": list(pre_review.get("pivotal_blocked_claims") or []),
            },
        )
        if policy_admitted:
            self._checkpoint("policy", context, calibration)
        return self._run_policy(context, calibration, fresh_session=fresh_session)

    @staticmethod
    def _policy_gate_decision(
        cal_rep: dict[str, Any],
        pre_review: dict[str, Any],
        primary_claims: dict[str, str],
        *,
        claim_meta: dict[str, dict[str, Any]] | None = None,
    ) -> tuple[bool, str]:
        """Three-way pre-policy gate: block on broken calibration or all-(policy-)claims pivotal failure; scope partial claims."""
        hard_msgs = list(cal_rep.get("hard_failures") or [])
        hard_codes = list(cal_rep.get("hard_codes") or [verifier.classify_hard_failure_code(m) for m in hard_msgs])
        # Allow admission when ONLY scoped PIVOTAL_TARGET_MISS and/or self-reported STAGE2A_STATUS_NOT_READY
        # remain, with zero global technical/convergence/fit failures (fail closed if ok=False with empty codes!).
        scoped_tolerable = {"PIVOTAL_TARGET_MISS", "STAGE2A_STATUS_NOT_READY"}
        non_pivotal_hards = [c for c in hard_codes if c not in scoped_tolerable]
        if not cal_rep.get("ok") and (
            not hard_codes
            or non_pivotal_hards
            or (not primary_claims and "PIVOTAL_TARGET_MISS" in hard_codes)
        ):
            return False, "generic_calibration_failed"
        has_stage2a_not_ready = "STAGE2A_STATUS_NOT_READY" in hard_codes
        if primary_claims:
            if pre_review.get("all_claims_pivotal_blocked"):
                return False, "all_claims_pivotal_blocked"
            if pre_review.get("all_policy_claims_pivotal_blocked"):
                return False, "all_policy_claims_pivotal_blocked"
            # Also block if failed identifiable pivotal targets cover all policy/model claims even without specialist recheck.
            piv_results = (cal_rep.get("metrics") or {}).get("pivotal_target_results") or []
            failed_claims: set[str] = set()
            for r in piv_results:
                if isinstance(r, dict) and r.get("identifiable_from_data", True) and not r.get("passed", True):
                    failed_claims.update(c for c in (r.get("claims") or []) if c in primary_claims)
            policy_claims = {
                c for c in primary_claims
                if str(((claim_meta or {}).get(c) or {}).get("claim_type") or "").strip().lower() != "empirical_forensic"
            }
            target_scope = policy_claims or set(primary_claims)
            if failed_claims and failed_claims >= target_scope:
                return False, "all_claims_pivotal_target_missed"
            if pre_review.get("pivotal_blocked_claims") or failed_claims:
                return True, "scoped_partial_claims"
            if pre_review.get("magnitude_caveated_claims"):
                return True, "admitted_magnitude_caveated"
            if has_stage2a_not_ready:
                return True, "admitted_stage2a_caveat"
            return True, "admitted"
        # Legacy workspaces without declared primary_claims: block only if an explicit pivotal fixable defect remained open.
        if pre_review.get("open_pivotal_fixable"):
            return False, "pivotal_issue_unresolved"
        if has_stage2a_not_ready:
            return True, "admitted_stage2a_caveat"
        return True, "admitted"

    def _write_host_policy_gate_artifact(
        self, *, policy_admitted: bool, gate_reason: str, cal_rep: dict[str, Any],
    ) -> None:
        """Write authoritative host policy-gate decision to host-owned `output/policy_gate.json` without mutating `calibration.json`."""
        out_dir = self.app_dir / "output"
        if out_dir.is_symlink():
            return
        try:
            out_dir.mkdir(parents=True, exist_ok=True)
            cal_m = cal_rep.get("metrics") if isinstance(cal_rep.get("metrics"), dict) else {}
            payload = {
                "policy_admitted": bool(policy_admitted),
                "policy_gate_reason": str(gate_reason),
                "cal_verify_ok": bool(cal_rep.get("ok")),
                "posterior_rhat": cal_m.get("posterior_rhat"),
                "posterior_rhat_borderline": bool(cal_m.get("posterior_rhat_borderline")),
                "hard_codes": list(cal_rep.get("hard_codes") or []),
            }
            dst = out_dir / "policy_gate.json"
            tmp = out_dir / ".policy_gate.json.tmp"
            tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
            os.replace(tmp, dst)
        except OSError:
            pass

    def _run_policy(
        self, context: _RunContext, calibration: _CalibrationState, *, fresh_session: bool,
    ) -> dict[str, Any]:
        claim_meta = self._active_claim_metadata()
        policy_admitted, gate_reason = self._policy_gate_decision(
            calibration.verification, calibration.review, calibration.claims, claim_meta=claim_meta,
        )
        self._write_host_policy_gate_artifact(
            policy_admitted=policy_admitted, gate_reason=gate_reason, cal_rep=calibration.verification,
        )
        if not policy_admitted:
            self._publication_status = "blocked_calibration"
            seal_led_blk = self._seal_mgr.load_ledger()
            if self.cfg.enable_holdout_seal and seal_led_blk.get("configured"):
                try:
                    self._seal_mgr.export_audit_json()
                    (self.log_dir / "holdout_seal_ledger.json").write_text(
                        json.dumps(seal_led_blk, indent=2), encoding="utf-8"
                    )
                except OSError:
                    pass
            # Persist pre-policy claim review so downstream readers/auditors see the exact blocking findings.
            pre_rev_json = json.dumps(calibration.review, indent=2)
            try:
                (self.log_dir / "claim_review.json").write_text(pre_rev_json, encoding="utf-8")
                cr_out = self.app_dir / "output" / "claim_review.json"
                cr_out.parent.mkdir(parents=True, exist_ok=True)
                if not cr_out.parent.is_symlink():
                    if cr_out.is_symlink():
                        cr_out.unlink()
                    cr_out.write_text(pre_rev_json, encoding="utf-8")
            except OSError:
                pass
            diag_ok, diag_bytes, diag_mut, diag_audit = self._write_blocked_diagnostic_report(
                context, calibration, gate_reason
            )
            handoff.write_handoff(self.app_dir, verification=calibration.verification, publication="blocked_calibration")
            meta = self._flush_partial_meta(
                status="blocked_calibration",
                policy_gate_reason=gate_reason,
                cal_verify_ok=bool(calibration.verification.get("ok")),
                cal_stop_reason=calibration.stop_reason,
                cal_visual_verdict=calibration.visual_verdict,
                cal_mech_verdict=calibration.mechanistic_verdict,
                cal_pre_policy_n_high=calibration.n_high,
                verify_ok=False,
                verify_hard_failures=calibration.verification.get("hard_failures") or [],
                verify_metrics=calibration.verification.get("metrics") or {},
                pre_policy_claim_review=calibration.review,
                pre_policy_review_cost_usd=calibration.review_cost_usd,
                stage5_pub_brief_ok=False,
                stage5_pub_brief_bytes=diag_bytes,
                stage5_blocked_diagnostic_ok=diag_ok,
                stage5_blocked_diagnostic_mutated_files=diag_mut,
                blocked_diagnostic_audit=diag_audit,
                modeling_handoff=handoff.HANDOFF,
            )
            self._final_meta_written = True
            return meta
        instruction = context.instruction
        is_deep = context.is_deep
        budget_scale = context.budget_scale
        s2_session = calibration.session
        primary_claims = calibration.claims
        pre_review = calibration.review
        pre_notice = claim_review.publication_notice(pre_review)
        claim_scope_prompt = claim_review.scope_prompt(primary_claims, claim_meta=claim_meta)

        # v3.5.2 Atomic Pre-Holdout Unlock at Stage 2a -> Stage 2b boundary (freezes model/ hashes & restores raw vault)
        unlock_header = ""
        holdout_notice = ""
        if self.cfg.enable_holdout_seal and self._seal_mgr.load_ledger().get("configured"):
            ul_led = self._seal_mgr.unlock_for_holdout()
            self._seal_active = False
            holdout_notice = self._seal_mgr.validation_notice(ul_led)
            unlock_header = (
                f"[HOST HOLDOUT UNLOCKED: Pre-holdout core calibration modules in `model/` and posterior state files in `output/` "
                f"are SHA-256 frozen with write bits cleared against accidental in-place edits (`{str(ul_led.get('pre_holdout_freeze_digest') or '')[:16]}`, "
                f"{len(ul_led.get('pre_holdout_freeze_files') or {})} frozen calibration file(s)), raw `data_collected/` "
                f"restored, `output/holdout_seal_audit.json` initialized (`holdout_looks={ul_led.get('holdout_looks', 1)}`, "
                f"`seal_status={ul_led.get('seal_status')}`). Score the frozen Stage-2a posterior/engine ONCE on the "
                f"unlocked holdout WITHOUT editing frozen calibration modules (`calibrate.py`, `engine.py`, `hyp_*.py`, "
                f"`likelihood.py`) or overwriting pre-holdout posterior files (`output/posterior*`). "
                f"NEVER run `model/reproduce.py` with `DMB_OUT_DIR=output/` in-place after unlock (always test it against a "
                f"temp directory like `DMB_OUT_DIR=/tmp/repro_check`) and only APPEND `holdout` keys/rows to "
                f"`output/calibration.json` / `output/calibration_fit.csv`! Place all Stage-2b code under downstream driver "
                f"names (`model/score_holdout.py`, `model/policy.py`, `model/figures.py`, `model/reproduce.py`, "
                f"`model/sensitivity.py`, `model/cea.py`, `model/stage2b_*.py`, `model/bibliography.py`) so `holdout_looks` stays strictly `1`!]\n\n"
            )

        # Stage 2b: Policy Counterfactuals, Paired PSA, Clean-Room reproduce.py & Working Report
        s2b_prompt = unlock_header + STAGE2B_PROMPT + (DEEP_STAGE2B_ADDENDUM if is_deep else "") + context.cloud_addendum
        cal_metrics_s2b = calibration.verification.get("metrics") if isinstance(calibration.verification.get("metrics"), dict) else {}
        cal_caveat_lines: list[str] = []
        if cal_metrics_s2b.get("posterior_rhat_borderline"):
            cal_caveat_lines.append(
                f"- **Borderline MCMC mixing (`R-hat={cal_metrics_s2b.get('posterior_rhat')}` > 1.05, <= 1.20):** "
                "Explicitly disclose this moderate convergence caveat in the Credibility Scope and sensitivity discussion."
            )
        if gate_reason == "admitted_stage2a_caveat":
            cal_caveat_lines.append(
                "- **Stage-2a builder readiness caveat (`policy_gate_reason=admitted_stage2a_caveat`):** "
                "The host gate admitted policy runs with zero global technical/convergence/pivotal failures despite an "
                "advisory `stage2a_status` flag; explicitly document the exact marginal diagnostic gap in `output/report.md`."
            )
        if cal_caveat_lines:
            s2b_prompt += "\n\n## Mandatory Pre-Policy Diagnostic Caveats to Disclose\n" + "\n".join(cal_caveat_lines) + "\n"
        if holdout_notice:
            s2b_prompt += "\n\n" + holdout_notice
        if pre_notice:
            ev_limited_ids = [str(x) for x in (pre_review.get("evidence_limited_ids") or []) if x]
            ev_id_note = (
                f" Specifically, address ALL evidence-limited finding IDs `{', '.join(ev_limited_ids)}` "
                "(even if an affected claim also carries an exploratory or magnitude-caveated tag)."
                if ev_limited_ids
                else ""
            )
            s2b_prompt += (
                "\nThe harness triaged these claims before policy analysis:\n"
                "- Any claim marked **Insufficient fit** failed decision-critical calibration after backtrack: "
                "quarantine its numbers strictly as exploratory and do NOT recommend a policy from it.\n"
                "- Any claim marked **Directional finding only (magnitude caveated)** has a robust directional sign "
                "across sensitivity bounds despite an open magnitude/precision defect: issue the directional policy "
                "conclusion clearly while explicitly caveating exact point-estimate/ICER precision.\n"
                "- Any claim marked **Evidence-limited** rests on a data-non-identifiable quantity: run a mandatory "
                "sensitivity/mechanism-fork envelope across its plausible range, report explicit conditional "
                "decision-flip thresholds (showing where the policy ranking holds vs. flips), and state what specific "
                f"observation or study would resolve the uncertainty (value of information).{ev_id_note}\n"
                "- Deliver full policy analysis for all independent passing claims.\n\n" + pre_notice
            )
        if calibration.timed_out:
            s2b_prompt = (
                "IMPORTANT RUNTIME GUARD & CONTINUATION HANDOFF: Your Stage-2a.5 pre-policy calibration repair "
                "TIMED OUT mid-flight. Inspect existing edits in `model/` first and verify `output/calibration.json` "
                "before running policy counterfactuals and `model/reproduce.py`.\n\n"
                + s2b_prompt
            )
        s2b_res = self._call_builder(
            "stage2b_policy_report",
            self._checkpoint_prompt(context, calibration.verification, s2b_prompt) if fresh_session else s2b_prompt,
            resume=not fresh_session,
            budget=self._builder_cap(28.0, budget_scale, min_headroom=8.0),
            session_id=s2_session,
        )

        # Stage 3: Full Deterministic Exit Verifier + Diminishing-Returns Ratchet Repairs + Monotonic Snapshot
        vrep = self._run_verify(stage="full")
        prev_v3_timed_out = bool(s2b_res.get("timed_out"))
        v3_best_snap = self.state_dir / "v3_best_snapshot"
        v3_best_score = self._score_workspace_state(vrep)
        verify_stop_reason = "verified_ok" if vrep.get("ok") else "not_run"
        if not vrep.get("ok"):
            self._save_snapshot(target_dir=v3_best_snap)
        for rep_i in range(1, max(0, int(self.cfg.max_verify_repairs)) + 1):
            if vrep.get("ok"):
                verify_stop_reason = "verified_ok"
                break
            rem_run = self._remaining_run_s()
            if rem_run is not None and rem_run < 480:
                verify_stop_reason = "run_deadline_reserve"
                break
            v3_prompt = STAGE3_REPAIR_PROMPT.format(verify_json=json.dumps(vrep, indent=2))
            if prev_v3_timed_out:
                v3_prompt = (
                    "IMPORTANT CONTINUATION HANDOFF: Your previous Stage-2b/Stage-3 pass stopped mid-flight "
                    "after editing files on disk. Inspect the edits you ALREADY made first and run "
                    "`model/reproduce.py` cleanly rather than restarting a fresh redesign.\n\n"
                    + v3_prompt
                )
            v3_res = self._call_builder(
                f"stage3_verify_repair_{rep_i}",
                v3_prompt,
                resume=True,
                budget=self._builder_cap(30.0 + 3.0 * rep_i, budget_scale, min_headroom=5.0),
                session_id=s2_session,
            )
            prev_v3_timed_out = bool(v3_res.get("timed_out"))
            vrep = self._run_verify(stage="full")
            curr_v3_score = self._score_workspace_state(vrep)
            if vrep.get("ok"):
                verify_stop_reason = "verified_ok"
                self._repair_progress_log.append(
                    {"loop": "stage3_verify", "iter": rep_i, "action": "stop_done", "reason": "verified_ok", "score": curr_v3_score}
                )
                break
            if prev_v3_timed_out:
                self._repair_progress_log.append(
                    {"loop": "stage3_verify", "iter": rep_i, "action": "continue_handoff", "reason": v3_res.get("timeout_reason") or "timed_out", "score": curr_v3_score}
                )
                verify_stop_reason = "max_repairs_after_timeout"
                continue
            action, reason = evaluate_repair_progress(
                v3_best_score, curr_v3_score, rel_tol=self.cfg.diminishing_returns_rel_tol
            )
            self._repair_progress_log.append(
                {"loop": "stage3_verify", "iter": rep_i, "action": action, "reason": reason, "score": curr_v3_score}
            )
            self._record_decision(
                "stage3_verify", action, reason=reason,
                inputs={"iter": rep_i, "prev_best": v3_best_score},
                candidate={"curr_score": curr_v3_score, "hard_failures": list(vrep.get("hard_failures") or [])[:5]},
            )
            if action == "continue_improved":
                v3_best_score = curr_v3_score
                self._save_snapshot(target_dir=v3_best_snap)
                verify_stop_reason = "max_repairs_reached"
            elif action == "rollback_stop":
                self._restore_snapshot(source_dir=v3_best_snap)
                vrep = self._run_verify(stage="full")
                verify_stop_reason = f"regressed_rolled_back:{reason}"
                break
            else:
                verify_stop_reason = f"diminishing_returns:{reason}"
                break

        if vrep.get("ok") or self._can_publish_with_caveats(vrep):
            self._save_snapshot()

        # Stage 4a: 3-Way Parallel Cross-Family Specialist Auditors
        ledger_p = self.state_dir / "v3_study_ledger.json"
        write_study_ledger(self.app_dir, ledger_p)
        all_imgs = self._find_output_pngs(cal_only=False)
        vjson = json.dumps(vrep, indent=2)
        s4a_specs = (
            ("math", "stage4a_critic_math", SPEC_MATH_PROMPT.format(instruction=instruction, verify_json=vjson, ledger_path=str(ledger_p)), [], "_math"),
            ("visual_cal", "stage4a_critic_visual_cal", SPEC_VISUAL_CAL_PROMPT.format(instruction=instruction, verify_json=vjson, ledger_path=str(ledger_p)), all_imgs, "_vis"),
            ("policy_prose", "stage4a_critic_policy_prose", SPEC_POLICY_PROSE_PROMPT.format(instruction=instruction, verify_json=vjson), [], "_pol"),
        )
        rem_4a = self._remaining_run_s()
        if rem_4a is not None and rem_4a <= 60:
            spec_objs: dict[str, dict[str, Any]] = {
                skey: {
                    "verdict": "ERROR",
                    "summary": f"Skipped Stage 4a specialist '{skey}' (run deadline reserve: {int(rem_4a)}s remaining).",
                    "critical_issues": [],
                }
                for skey in ("math", "visual_cal", "policy_prose")
            }
        else:
            guard_snap_4a = self.state_dir / "critic_guard_snapshot"
            self._save_snapshot(target_dir=guard_snap_4a)
            with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:
                futs = {
                    skey: ex.submit(self._call_critic, stag, sprompt + claim_scope_prompt, images=simgs, home_suffix=ssuf)
                    for skey, stag, sprompt, simgs, ssuf in s4a_specs
                }
                s4a_res_map = {skey: fut.result() for skey, fut in futs.items()}

            # P0-2 Fix: Roll back strictly from dedicated guard snapshot if any Stage 4a critic mutated workspace files
            if self._handle_critic_mutations(
                [(f"stage4a_critic_{k}", r) for k, r in s4a_res_map.items()],
                stage_label="stage4a",
                restore_from_snapshot=False,
            ):
                self._restore_snapshot(source_dir=guard_snap_4a, exact=True)
                vrep = self._run_verify(stage="full")

            spec_objs = {
                skey: _parse_critic_verdict(s4a_res_map[skey], skey) for skey in ("math", "visual_cal", "policy_prose")
            }
        # P1-3 Fix: Retry any errored mandatory Stage 4a specialist critic once (if run deadline allows)
        rem_for_retry = self._remaining_run_s()
        if rem_for_retry is None or rem_for_retry > 360:
            for skey, stag, sprompt, simgs, ssuf in s4a_specs:
                if str(spec_objs[skey].get("verdict") or "").upper() == "ERROR":
                    retry_res, retry_mut, _ = self._run_guarded_critic(
                        f"{stag}_retry",
                        sprompt + claim_scope_prompt,
                        stage_label="stage4a_retry",
                        images=simgs,
                        home_suffix=f"{ssuf}_r",
                    )
                    if retry_mut:
                        vrep = self._run_verify(stage="full")
                    retry_obj = _parse_critic_verdict(retry_res, skey)
                    if str(retry_obj.get("verdict") or "").upper() != "ERROR":
                        spec_objs[skey] = retry_obj

        high_issues, med_chart_issues = merge_specialist_issues(spec_objs)
        merged_issues = high_issues + med_chart_issues
        any_revise = any(str(spec_objs[k].get("verdict") or "").upper() == "REVISE" for k in spec_objs)
        any_error = any(str(spec_objs[k].get("verdict") or "").upper() == "ERROR" for k in spec_objs)
        # P1-3 Fix: Never collapse a REVISE verdict with missing/empty issue entries into PASS
        if any_revise and not merged_issues:
            for skey in ("math", "visual_cal", "policy_prose"):
                if str(spec_objs[skey].get("verdict") or "").upper() == "REVISE":
                    synthesized = {
                        "id": f"{skey.upper()}-01",
                        "severity": "HIGH",
                        "specialist": skey,
                        "claim": str(spec_objs[skey].get("summary") or f"{skey} specialist requested revision")[:240],
                        "evidence": f"stage4a_critic_{skey}",
                        "fix": "Address specialist revision summary and re-run model/reproduce.py",
                    }
                    high_issues.append(synthesized)
                    merged_issues.append(synthesized)
        overall_crit_verdict = (
            "REVISE" if any_revise else ("ERROR" if any_error else "PASS")
        )
        crit_obj = {
            "verdict": overall_crit_verdict,
            "summary": " | ".join(f"{k}: {spec_objs[k].get('summary', '')}" for k in ("math", "visual_cal", "policy_prose")),
            "specialist_verdicts": {k: spec_objs[k].get("verdict") for k in spec_objs},
            "critical_issues": merged_issues,
            "raw_specialists": spec_objs,
        }
        (self.app_dir / "cross_model_critique.json").write_text(json.dumps(crit_obj, indent=2), encoding="utf-8")

        signoff_obj: dict[str, Any] = {"verdict": "SKIPPED", "critical_issues": []}
        if crit_obj["verdict"] == "REVISE" and merged_issues:
            s4a_res = self._call_builder(
                "stage4a_critic_repair",
                STAGE4_REPAIR_PROMPT.format(
                    critique_json=json.dumps({"summary": crit_obj.get("summary"), "critical_issues": merged_issues}, indent=2)
                ),
                resume=True,
                budget=self._builder_cap(38.0, budget_scale, min_headroom=6.0),
                session_id=s2_session,
            )
            vrep = self._run_verify(stage="full")
            if not vrep.get("ok") and not self._can_publish_with_caveats(vrep):
                s4a_fix_prompt = STAGE3_REPAIR_PROMPT.format(verify_json=json.dumps(vrep, indent=2))
                if s4a_res.get("timed_out"):
                    s4a_fix_prompt = (
                        "IMPORTANT RUNTIME GUARD & CONTINUATION HANDOFF: Your Stage-4a critic repair TIMED OUT "
                        "mid-flight after editing files on disk. Inspect the edits you ALREADY made first, finish "
                        "running `model/reproduce.py` cleanly, and do NOT restart a fresh redesign.\n\n"
                        + s4a_fix_prompt
                    )
                self._call_builder(
                    "stage4a_post_repair_verify_fix",
                    s4a_fix_prompt,
                    resume=True,
                    budget=self._builder_cap(41.0, budget_scale, min_headroom=4.0),
                    session_id=s2_session,
                )
                vrep = self._run_verify(stage="full")
            if vrep.get("ok") or self._can_publish_with_caveats(vrep):
                self._save_snapshot()
            elif self._restore_snapshot():
                vrep = self._run_verify(stage="full")

            # Stage 4b: Fast Post-Repair Sign-Off + Mandatory Post-Sync Verifier Re-Gate (P0 Fix #3)
            so_res, so_mut, _ = self._run_guarded_critic(
                "stage4b_critic_signoff",
                CRITIC_SIGNOFF_PROMPT.format(
                    prior_critique_json=json.dumps({"summary": crit_obj.get("summary"), "critical_issues": merged_issues}, indent=2),
                    verify_json=json.dumps(vrep, indent=2),
                ) + claim_scope_prompt,
                stage_label="stage4b",
                images=self._find_output_pngs(cal_only=False)[:4],
                budget=2.0,
                home_suffix="_signoff",
            )
            if so_mut:
                vrep = self._run_verify(stage="full")
            signoff_obj = (
                {"verdict": "ERROR", "summary": "Stage 4b sign-off critic mutated protected workspace artifacts.", "critical_issues": []}
                if so_mut
                else _parse_critic_verdict(so_res, "signoff")
            )
            (self.app_dir / "cross_model_signoff.json").write_text(json.dumps(signoff_obj, indent=2), encoding="utf-8")
            so_high = [
                it for it in (signoff_obj.get("critical_issues") or [])
                if isinstance(it, dict) and str(it.get("severity") or "HIGH").upper() == "HIGH"
            ]
            if str(signoff_obj.get("verdict") or "").upper() == "REVISE" and so_high:
                self._call_builder(
                    "stage4b_sync_fix",
                    STAGE4B_SYNC_PROMPT.format(
                        signoff_json=json.dumps({"summary": signoff_obj.get("summary"), "critical_issues": so_high[:3]}, indent=2)
                    ),
                    resume=True,
                    budget=self._builder_cap(44.0, budget_scale, min_headroom=4.0),
                    session_id=s2_session,
                    effort="medium",
                )
                vrep = self._run_verify(stage="full")
                if not vrep.get("ok") and not self._can_publish_with_caveats(vrep):
                    self._call_builder(
                        "stage4b_post_sync_verify_fix",
                        STAGE3_REPAIR_PROMPT.format(verify_json=json.dumps(vrep, indent=2)),
                        resume=True,
                        budget=self._builder_cap(46.0, budget_scale, min_headroom=3.0),
                        session_id=s2_session,
                    )
                    vrep = self._run_verify(stage="full")
                if vrep.get("ok") or self._can_publish_with_caveats(vrep):
                    self._save_snapshot()
                elif self._restore_snapshot():
                    vrep = self._run_verify(stage="full")

        # Recheck every unresolved pre-policy HIGH, any resolved pre-policy HIGH whose cited artifact changed
        # post-unlock, plus all Stage 4a/4b HIGHs on the final artifacts.
        current_hashes = self._hash_locked_files(include_publication=True)
        pre_all = list(pre_review.get("findings") or [])
        resolved_pre: list[dict[str, Any]] = []
        unresolved_pre: list[dict[str, Any]] = []
        for item in pre_all:
            art = item.get("recheck_artifact") if isinstance(item.get("recheck_artifact"), dict) else None
            art_unchanged = bool(
                art
                and isinstance(art.get("path"), str)
                and isinstance(art.get("sha256"), str)
                and current_hashes.get(art["path"]) == art["sha256"]
            )
            if item.get("status") == "resolved" and art_unchanged:
                resolved_pre.append(item)
            else:
                unresolved_pre.append(item)
        findings = unresolved_pre + [
            finding
            for source, review in (*spec_objs.items(), ("signoff", signoff_obj))
            for finding in claim_review.high_findings(source, review)
        ]
        # Never hide an errored mandatory Stage 4a specialist behind another specialist's REVISE verdict.
        for skey, sobj in spec_objs.items():
            if str(sobj.get("verdict") or "").upper() == "ERROR":
                findings.append({
                    "review_id": f"stage4a_critic_{skey}:error",
                    "review_source": f"stage4a_critic_{skey}",
                    "severity": "HIGH",
                    "claim": f"Mandatory Stage 4a specialist critic '{skey}' unavailable (ERROR); final audit incomplete.",
                    "scope_known": False,
                    "decision_impact": "non_pivotal",
                    "root_cause": "review_unavailable",
                })
        review, vrep = self._recheck_findings(
            "stage4b_finding_recheck", "final model and policy", primary_claims, findings, vrep, stage="full",
        )
        if resolved_pre:
            review["findings"] = resolved_pre + list(review.get("findings") or [])
        review_json = json.dumps(review, indent=2)
        (self.log_dir / "claim_review.json").write_text(review_json, encoding="utf-8")
        review_output = self.app_dir / "output" / "claim_review.json"
        if not review_output.parent.is_symlink():
            if review_output.is_symlink():
                review_output.unlink()
            review_output.write_text(review_json, encoding="utf-8")
        review_notice = claim_review.publication_notice(review) + self._seal_mgr.validation_notice(
            self._seal_mgr.load_ledger(),
        )

        critic_review_complete = bool(
            not any_error
            and str(crit_obj.get("verdict") or "").upper() != "ERROR"
            and str(signoff_obj.get("verdict") or "").upper() != "ERROR"
        )
        vrep, publication = self._publish(context, s2_session, vrep, review_notice, critic_review_complete)

        seal_led_final = self._seal_mgr.load_ledger()
        if self.cfg.enable_holdout_seal and seal_led_final.get("configured"):
            try:
                (self.log_dir / "holdout_seal_ledger.json").write_text(
                    json.dumps(seal_led_final, indent=2), encoding="utf-8"
                )
            except OSError:
                pass

        builder_cost, critic_cost, total_cost = compute_exact_total_cost(self.stages, self.cfg.builder)
        meta = {
            "version": __version__,
            "status": "completed",
            "resumed_from": self.cfg.resume_from,
            "last_checkpoint": self._last_checkpoint,
            "mode": self.cfg.mode,
            "seal_status": seal_led_final.get("seal_status", "not_configured"),
            "holdout_looks": int(seal_led_final.get("holdout_looks", 0)),
            "g1_repair_status": self._g1_repair_status,
            "stage125_data_gate": dict(self._stage125_summary),
            "publication_status": self._publication_status,
            **calibration.consortium,
            "launcher": self.cfg.launcher,
            "compute": context.comp_st,
            "builder": f"{self.cfg.builder}:{self.cfg.builder_model}",
            "critic": f"{self.cfg.critic}:{self.cfg.critic_model}",
            "critic_fallback_model": self.cfg.critic_fallback_model,
            "idle_timeout_s": self.cfg.idle_timeout_s,
            "run_deadline_s": self.cfg.run_deadline_s,
            "total_seconds": round(time.monotonic() - context.t_start, 1),
            "builder_cost_usd": builder_cost,
            "critic_cost_usd": critic_cost,
            "total_cost_usd": total_cost,
            "prior_attempt_cost_usd": round(self._prior_attempt_cost_usd, 4),
            "prior_attempt_stages": list(self._prior_attempt_stages),
            "cumulative_cost_including_prior_attempts_usd": round(total_cost + self._prior_attempt_cost_usd, 4),
            "policy_gate_reason": gate_reason,
            "total_input_tokens": sum(int(s.get("input_tokens") or 0) for s in self.stages),
            "total_cached_tokens": sum(int(s.get("cached_tokens") or 0) for s in self.stages),
            "total_output_tokens": sum(int(s.get("output_tokens") or 0) for s in self.stages),
            "cal_verify_ok": bool(calibration.verification.get("ok")),
            "cal_stop_reason": calibration.stop_reason,
            "cal_visual_verdict": calibration.visual_verdict,
            "cal_mech_verdict": calibration.mechanistic_verdict,
            "cal_pre_policy_n_high": calibration.n_high,
            "pre_policy_claim_review": pre_review,
            "pre_policy_review_cost_usd": calibration.review_cost_usd,
            "verify_ok": bool(vrep.get("ok")),
            "verify_stop_reason": verify_stop_reason,
            "verify_hard_failures": vrep.get("hard_failures") or [],
            "verify_metrics": vrep.get("metrics") or {},
            "critic_verdict": crit_obj.get("verdict"),
            "critic_review_complete": critic_review_complete,
            "critic_mutations": list(self._critic_mutations),
            "critic_n_high": len(high_issues),
            "critic_n_med_chart": len(med_chart_issues),
            "critic_specialists": crit_obj.get("specialist_verdicts"),
            "signoff_verdict": signoff_obj.get("verdict"),
            "signoff_n_high": len(signoff_obj.get("critical_issues") or []),
            "claim_review": review,
            "repair_progress_log": list(self._repair_progress_log),
            **publication,
            "stages": self.stages,
        }
        self._write_meta_atomic(meta)
        self._final_meta_written = True
        return meta


    def _write_blocked_diagnostic_report(
        self, context: _RunContext, calibration: _CalibrationState, gate_reason: str,
    ) -> tuple[bool, int, list[str], dict[str, Any]]:
        """Write a strictly read-only Blocked Diagnostic & Abstention Report when pre-policy calibration fails.

        Keeps the holdout physically sealed (`holdout_looks=0`) and SHA-256 locks all model/calibration/contract
        artifacts so the diagnostic writer can ONLY produce abstention deliverables in `output/`.
        """
        rem = self._remaining_run_s()
        if rem is not None and rem < 120:
            return False, 0, [], {}
        allowed_outputs = {
            "output/report.md",
            "output/publication_brief.md",
            "output/bibliography.json",
            "output/answer.json",
            "output/claim_provenance.json",
        }
        # v3.6 P1-2: Allow emitting output/model_spec.yaml ONLY if Stage 2a did not already create one
        # (existing Stage-2a model_spec.yaml stays strictly SHA-256 locked!).
        ms_p = self.app_dir / "output" / "model_spec.yaml"
        if not ms_p.exists() and not ms_p.is_symlink():
            allowed_outputs.add("output/model_spec.yaml")
        diag_snap = self.state_dir / "blocked_diag_snapshot"
        self._save_snapshot(target_dir=diag_snap)
        pre_hashes = {
            k: v for k, v in self._hash_locked_files().items() if k not in allowed_outputs
        }
        seal_led = self._seal_mgr.load_ledger()
        seal_status = str(seal_led.get("seal_status") or "not_configured")
        holdout_looks = int(seal_led.get("holdout_looks") or 0)
        review_notice = claim_review.publication_notice(calibration.review) + self._seal_mgr.validation_notice(
            seal_led,
        )
        v_summary = {
            "ok": bool(calibration.verification.get("ok")),
            "hard_failures": (calibration.verification.get("hard_failures") or [])[:20],
            "warnings": (calibration.verification.get("warnings") or [])[:20],
            "pivotal_target_results": (calibration.verification.get("metrics") or {}).get("pivotal_target_results") or [],
        }
        prompt = STAGE5_BLOCKED_DIAGNOSTIC_PROMPT.format(
            gate_reason=gate_reason,
            seal_status=seal_status,
            holdout_looks=holdout_looks,
            verify_json=json.dumps(v_summary, indent=2),
            review_notice=review_notice or "(No additional specialist notice.)",
        )
        self._call_builder(
            "stage5_blocked_diagnostic_report",
            prompt,
            resume=True,
            budget=self._builder_cap(32.0, context.budget_scale, min_headroom=3.0),
            session_id=calibration.session,
            effort="medium",
        )
        post_hashes = {
            k: v for k, v in self._hash_locked_files().items() if k not in allowed_outputs
        }
        mutated = sorted(
            k for k in set(pre_hashes) | set(post_hashes) if pre_hashes.get(k) != post_hashes.get(k)
        )
        pub_p = self.app_dir / "output" / "publication_brief.md"
        rep_p = self.app_dir / "output" / "report.md"
        ans_p = self.app_dir / "output" / "answer.json"
        if mutated:
            self._restore_snapshot(source_dir=diag_snap, exact=True)
            for p in (pub_p, rep_p):
                if p.is_file() and not p.is_symlink():
                    try:
                        p.unlink()
                    except OSError:
                        pass
            return False, 0, mutated, {}

        seal_note = (
            "the holdout remains physically sealed (`seal_status=sealed`, `holdout_looks=0`)"
            if seal_status == "sealed" and holdout_looks == 0
            else f"authoritative holdout ledger state is `seal_status={seal_status}`, `holdout_looks={holdout_looks}`"
        )
        banner = (
            f"# STATUS: BLOCKED — CALIBRATION GATE NOT PASSED (DO NOT USE FOR POLICY DECISION)\n\n"
            f"> **Host Gate Verdict:** `status=blocked_calibration` (`policy_gate_reason={gate_reason}`). "
            f"Stage 2b policy counterfactuals were withheld; {seal_note}.\n\n"
        )
        for doc_p in (pub_p, rep_p):
            if doc_p.is_file() and not doc_p.is_symlink() and not doc_p.parent.is_symlink():
                try:
                    body = doc_p.read_text(encoding="utf-8", errors="replace")
                    prefix = ""
                    if "STATUS: BLOCKED" not in body[:300].upper():
                        prefix += banner
                    if review_notice and review_notice.strip() not in body:
                        prefix += review_notice
                    if prefix:
                        doc_p.write_text(prefix + body, encoding="utf-8")
                except OSError:
                    pass
        if ans_p.is_file() and not ans_p.is_symlink() and not ans_p.parent.is_symlink():
            try:
                ans_obj = json.loads(ans_p.read_text(encoding="utf-8"))
                if isinstance(ans_obj, dict):
                    ans_obj["decision_readiness"] = "blocked_calibration"
                    ans_obj["policy_gate_reason"] = gate_reason
                    ans_obj["policy_recommendation"] = None
                    ans_obj["seal_status"] = seal_status
                    ans_obj["holdout_looks"] = holdout_looks
                    ans_p.write_text(json.dumps(ans_obj, indent=2), encoding="utf-8")
            except Exception:
                pass
        # v3.6 P1-2: Audit blocked-report completeness (valid YAML model_spec.yaml + verified claim_provenance.json + reproduce.py).
        prov_hard: list[str] = []
        prov_warn: list[str] = []
        prov_metrics: dict[str, Any] = {}
        locked_dc = self._locked_contract_path()
        try:
            verifier.check_claim_provenance(
                self.app_dir,
                prov_hard,
                prov_warn,
                prov_metrics,
                locked_contract_path=locked_dc if locked_dc.is_file() else None,
            )
        except Exception as exc:
            prov_hard.append(f"claim_provenance check raised: {exc}")

        model_spec_valid = False
        model_spec_err = ""
        if ms_p.is_file() and not ms_p.is_symlink() and not ms_p.parent.is_symlink():
            try:
                import yaml as _yaml
                ms_doc = _yaml.safe_load(ms_p.read_text(encoding="utf-8"))
                if isinstance(ms_doc, dict) and len(ms_doc) >= 2:
                    json_errs = verifier._validate_json_safe_tree(ms_doc)
                    if not json_errs:
                        model_spec_valid = True
                    else:
                        model_spec_err = json_errs[0]
                else:
                    model_spec_err = "output/model_spec.yaml must be a non-empty YAML mapping (>=2 keys)"
            except Exception as exc:
                model_spec_err = f"output/model_spec.yaml YAML parse error: {exc}"
        elif ms_p.is_symlink():
            model_spec_err = "output/model_spec.yaml must not be a symlink"

        cp_path = self.app_dir / "output" / "claim_provenance.json"
        cp_present = bool(cp_path.is_file() and not cp_path.is_symlink())
        cp_metric = prov_metrics.get("claim_provenance_verified")
        cp_verified: bool | None = (not prov_hard) if (cp_metric is not None or cp_present or prov_hard) else None
        repro_p = self.app_dir / "model" / "reproduce.py"
        repro_bytes = int(repro_p.stat().st_size) if repro_p.is_file() and not repro_p.is_symlink() else 0
        repro_broken_ma_lib = False
        if repro_p.is_file() and not repro_p.is_symlink() and not (self.app_dir / "ma_lib").is_dir():
            try:
                repro_txt = repro_p.read_text(encoding="utf-8", errors="replace")
                if re.search(r"^\s*(?:from|import)\s+ma_lib\b", repro_txt, re.M):
                    repro_broken_ma_lib = True
            except OSError:
                pass
        diag_audit = {
            "model_spec_present": bool(ms_p.is_file() and not ms_p.is_symlink() and ms_p.stat().st_size > 20),
            "model_spec_valid": model_spec_valid,
            "model_spec_error": model_spec_err or None,
            "claim_provenance_present": cp_present,
            "claim_provenance_summary": cp_metric,
            "claim_provenance_verified": cp_verified,
            "claim_provenance_hard_failures": prov_hard[:6],
            "reproduce_py_bytes": repro_bytes,
            "reproduce_py_thin_wrapper": bool(0 < repro_bytes < 1200),
            "reproduce_py_broken_ma_lib_import": repro_broken_ma_lib,
        }
        pub_bytes = int(pub_p.stat().st_size) if pub_p.is_file() and not pub_p.is_symlink() else 0
        has_report = pub_bytes > 500 or (rep_p.is_file() and not rep_p.is_symlink() and rep_p.stat().st_size > 500)
        spec_ok = (not ms_p.exists() and not ms_p.is_symlink()) or model_spec_valid
        prov_ok = (cp_verified is not False)
        diag_ok = bool(has_report and spec_ok and prov_ok)
        return diag_ok, pub_bytes, [], diag_audit

    def _publish(
        self, context: _RunContext, s2_session: str, vrep: dict[str, Any],
        review_notice: str, critic_review_complete: bool,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        # Stage 5: Strictly Read-Only Human Publication Layer (IMRaD brief + full SHA-256 lock).
        pub_brief_ok = False
        pub_brief_bytes = 0
        mutated_files: list[str] = []
        pub_honesty_issues: list[str] = []
        stage5_rejected_mutated = False
        docx_info: dict[str, int] | None = None
        can_publish = bool(vrep.get("ok") or self._can_publish_with_caveats(vrep))
        handoff.write_handoff(self.app_dir, verification=vrep, publication="pending")
        rem_s5 = self._remaining_run_s()
        eligible_for_pub = bool(can_publish and (critic_review_complete or self.cfg.allow_unreviewed_publish))
        deadline_skipped_pub = bool(eligible_for_pub and rem_s5 is not None and rem_s5 < 60)
        if eligible_for_pub and not deadline_skipped_pub:
            # Export authoritative holdout_seal_audit.json strictly BEFORE Stage 5 SHA-256 lock!
            if self.cfg.enable_holdout_seal and self._seal_mgr.load_ledger().get("configured"):
                self._seal_mgr.export_audit_json()
            self._save_snapshot()
            pre_hashes = self._hash_locked_files()
            s5_prompt = STAGE5_PUBLISH_PROMPT + (DEEP_STAGE5_ADDENDUM if context.is_deep else "")
            if review_notice:
                s5_prompt += (
                    "\nThe following findings remain unresolved. Carry them into the credibility scope and "
                    "qualify affected conclusions throughout. Keep other conclusions that have their own evidence.\n\n"
                    + review_notice
                )
            if not vrep.get("ok"):
                caveats_txt = "\n".join(f"- {hf}" for hf in (vrep.get("hard_failures") or [])[:10])
                s5_prompt += (
                    "\n\n## Mandatory Unresolved Verification Caveats (Disclose Prominently in Credibility Scope)\n"
                    "The locked model passed clean-room reproduction, numeric invariants, and convergence checks, "
                    "but retained the following unresolved calibration/fit warnings that MUST be disclosed transparently "
                    "in your Credibility Scope and Section 3 Credibility Gate Box:\n"
                    f"{caveats_txt}\n"
                )
            elif isinstance(vrep.get("metrics"), dict) and vrep["metrics"].get("posterior_rhat_borderline"):
                s5_prompt += (
                    "\n\n## Mandatory Mixing Caveat (Disclose in Credibility Scope)\n"
                    f"- Posterior chain mixing was borderline (`R-hat={vrep['metrics'].get('posterior_rhat')}`, > 1.05 and <= 1.20); "
                    "disclose this explicitly in the Credibility Scope and limitations.\n"
                )
            self._call_builder(
                "stage5_publish_imrad",
                s5_prompt,
                resume=True,
                budget=self._builder_cap(49.0, context.budget_scale, min_headroom=4.0),
                session_id=s2_session,
            )
            post_hashes = self._hash_locked_files()
            mutated_files = sorted(k for k in set(pre_hashes) | set(post_hashes) if pre_hashes.get(k) != post_hashes.get(k))
            pub_p = self.app_dir / "output" / "publication_brief.md"
            if mutated_files:
                # P0-4 Fix: Restore full verified snapshot, reject tainted brief, and re-verify integrity!
                self._restore_snapshot()
                if pub_p.is_file():
                    try:
                        pub_p.unlink()
                    except OSError:
                        pass
                stage5_rejected_mutated = True
                vrep = self._run_verify(stage="full")
            elif pub_p.is_file() and not pub_p.is_symlink() and not pub_p.parent.is_symlink():
                pub_honesty_issues = verifier.check_publication_brief_honesty(self.app_dir)
                if pub_honesty_issues and (self._remaining_run_s() is None or self._remaining_run_s() > 120):
                    # One SHA-256-locked prose-only correction pass if newly generated brief contradicts holdout audit.
                    self._call_builder(
                        "stage5_publish_honesty_fix",
                        "Edit ONLY `output/publication_brief.md` (do NOT touch any model/ or other output/ files!) to fix "
                        "the following holdout-audit contradiction(s) so the brief accurately reflects `output/holdout_seal_audit.json`:\n"
                        + "\n".join(f"- {iss}" for iss in pub_honesty_issues),
                        resume=True,
                        budget=self._builder_cap(50.0, context.budget_scale, min_headroom=2.0),
                        session_id=s2_session,
                        effort="medium",
                    )
                    post_fix_hashes = self._hash_locked_files()
                    fix_mut = sorted(k for k in set(pre_hashes) | set(post_fix_hashes) if pre_hashes.get(k) != post_fix_hashes.get(k))
                    if fix_mut:
                        mutated_files = fix_mut
                        self._restore_snapshot()
                        try:
                            pub_p.unlink(missing_ok=True)
                        except OSError:
                            pass
                        stage5_rejected_mutated = True
                        vrep = self._run_verify(stage="full")
                        pub_honesty_issues = []
                    else:
                        if pub_p.is_symlink() or pub_p.parent.is_symlink():
                            pub_honesty_issues = ["output/publication_brief.md became a symlink after honesty fix"]
                        else:
                            pub_honesty_issues = verifier.check_publication_brief_honesty(self.app_dir)
                if not stage5_rejected_mutated and pub_p.is_file() and not pub_p.is_symlink() and not pub_p.parent.is_symlink():
                    pub_brief_bytes = int(pub_p.stat().st_size)
                    pub_brief_ok = pub_brief_bytes > 4000 and not pub_honesty_issues
                    if pub_brief_ok and review_notice:
                        brief = pub_p.read_text(encoding="utf-8")
                        if not brief.startswith(review_notice):
                            pub_brief_bytes = pub_p.write_bytes((review_notice + brief).encode("utf-8"))
        if pub_brief_ok:
            self._publication_status = "published_with_caveats" if review_notice or not vrep.get("ok") else "published"
        elif stage5_rejected_mutated:
            self._publication_status = "rejected_mutated_files"
        elif deadline_skipped_pub:
            self._publication_status = "deadline_skipped_verified"
        else:
            self._publication_status = "skipped_or_blocked"

        handoff.write_handoff(self.app_dir, verification=vrep, publication=self._publication_status)
        export_status = "not_requested"
        if self.cfg.export_docx:
            export_status = "no_accepted_brief"
            if pub_brief_ok:
                try:
                    docx_info = handoff.export_docx(self.app_dir)
                    export_status = "exported"
                except Exception as exc:
                    export_status = "retryable_error"
                    print(f"[v3] Word export failed: {exc}", flush=True)

        return vrep, {
            "stage5_pub_brief_ok": pub_brief_ok,
            "stage5_pub_brief_bytes": pub_brief_bytes,
            "stage5_mutated_files": mutated_files,
            "stage5_pub_honesty_issues": pub_honesty_issues,
            "stage5_rejected_mutated": stage5_rejected_mutated,
            "stage5_docx": docx_info,
            "docx_export_status": export_status,
            "benchmark_grade": "external",
            "modeling_handoff": handoff.HANDOFF,
        }
