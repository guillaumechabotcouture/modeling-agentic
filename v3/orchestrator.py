"""Core 5-stage (+ Stage 2a.5 pre-policy gate) scientific orchestrator for modeling-agentic v3.

Stages:
  - Stage 1: Primary data acquisition, interactive Python forensics, and 50-line scope contract
  - Stage 2a: Mechanistic model, Bayesian calibration, identifiability, trial replay & calibration plot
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
import hashlib
import json
import math
import os
import re
import shutil
import statistics
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from v3 import publish, verifier
from v3.adapters import run_claude, run_codex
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
    STAGE1_PROMPT,
    STAGE2A_MECH_CRITIC_PROMPT,
    STAGE2A_PROMPT,
    STAGE2A_REPAIR_PROMPT,
    STAGE2B_PROMPT,
    STAGE3_REPAIR_PROMPT,
    STAGE4B_SYNC_PROMPT,
    STAGE4_REPAIR_PROMPT,
    STAGE5_PUBLISH_PROMPT,
)


def extract_json_object(text: str) -> dict[str, Any] | None:
    """Extract the best matching verdict JSON object from raw LLM text (never fooled by quoted snippets)."""
    if not text:
        return None
    text = text.strip()
    # 1. Inspect fenced JSON blocks, requiring a verdict/critical_issues key and preferring the LAST match
    fenced_hits: list[dict[str, Any]] = []
    for m in re.finditer(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL):
        try:
            obj = json.loads(m.group(1))
            if isinstance(obj, dict) and ("verdict" in obj or "critical_issues" in obj):
                fenced_hits.append(obj)
        except ValueError:
            pass
    if fenced_hits:
        return fenced_hits[-1]
    # 2. Linear raw_decode scan over the trailing 16 KB (avoids O(n^2) rescans on long text)
    tail = text[-16384:]
    dec = json.JSONDecoder()
    hits: list[dict[str, Any]] = []
    pos = 0
    while True:
        idx = tail.find("{", pos)
        if idx == -1:
            break
        try:
            obj, end = dec.raw_decode(tail, idx)
            if isinstance(obj, dict) and ("verdict" in obj or "critical_issues" in obj):
                hits.append(obj)
            pos = max(idx + 1, end)
        except ValueError:
            pos = idx + 1
    if hits:
        return hits[-1]
    try:
        obj = json.loads(text)
        if isinstance(obj, dict) and ("verdict" in obj or "critical_issues" in obj):
            return obj
    except ValueError:
        pass
    return None


def _parse_critic_verdict(res: dict[str, Any], label: str) -> dict[str, Any]:
    """Fail-closed critic verdict parser: crashed, timed-out, or unparseable output returns ERROR (never PASS)."""
    if res.get("timed_out") or int(res.get("rc") or 0) != 0:
        return {
            "verdict": "ERROR",
            "summary": f"{label} critic failed (rc={res.get('rc')}, timed_out={res.get('timed_out')})",
            "critical_issues": [],
        }
    obj = extract_json_object(res.get("final_text") or "")
    if obj is None or str(obj.get("verdict") or "").upper() not in ("PASS", "REVISE"):
        return {
            "verdict": "ERROR",
            "summary": f"{label} critic returned non-JSON or missing PASS/REVISE verdict",
            "critical_issues": [],
        }
    return obj


def _to_float_safe(x: Any) -> float | None:
    try:
        v = float(x)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def write_study_ledger(app_dir: Path, out_path: Path) -> Path:
    """Deterministically compile a prose-free structured audit ledger for Stage 4a specialists."""
    out = app_dir / "output"
    ledger: dict[str, Any] = {
        "files_model": sorted(p.name for p in (app_dir / "model").glob("*.py")) if (app_dir / "model").is_dir() else [],
        "files_figures": sorted(p.name for p in out.glob("*.png")) if out.is_dir() else [],
    }
    if (app_dir / "decision_contract.yaml").is_file():
        ledger["decision_contract_yaml"] = (app_dir / "decision_contract.yaml").read_text(encoding="utf-8")[:6000]
    for fn, key, cap in (
        ("answer.json", "answer", 8000),
        ("calibration.json", "calibration", 10000),
        ("sensitivity.json", "sensitivity", 8000),
    ):
        p = out / fn
        if p.is_file():
            raw = p.read_text(encoding="utf-8", errors="replace")
            try:
                obj = json.loads(raw)
                s = json.dumps(obj, indent=1)
                ledger[key] = obj if len(s) <= cap else s[:cap] + "... [truncated]"
            except Exception:
                ledger[key] = raw[:cap]

    cfp = out / "calibration_fit.csv"
    if cfp.is_file():
        by_ss: dict[str, list[dict[str, Any]]] = {}
        with cfp.open(encoding="utf-8", errors="replace") as f:
            for row in csv.DictReader(f):
                sp = (row.get("split") or "unknown").strip().lower()
                mt = (row.get("metric") or "").strip()
                st = (row.get("stratum") or "").strip()
                k = f"{sp}:{mt}[{st}]" if st and st.lower() not in ("national", "all", "") else f"{sp}:{mt}"
                by_ss.setdefault(k, []).append(row)
        cal_sum: dict[str, Any] = {}
        for k, rows in by_ss.items():
            obs = [_to_float_safe(r.get("observed")) for r in rows]
            mod = [_to_float_safe(r.get("modeled")) for r in rows]
            lo = [_to_float_safe(r.get("ci_low") or r.get("modeled_low")) for r in rows]
            hi = [_to_float_safe(r.get("ci_high") or r.get("modeled_high")) for r in rows]
            pairs = [(o, m) for o, m in zip(obs, mod) if o is not None and m is not None]
            if not pairs:
                continue
            s_obs = sum(abs(o) for o, _ in pairs)
            wape = sum(abs(m - o) for o, m in pairs) / s_obs if s_obs > 0 else None
            rel = [(m - o) / abs(o) for o, m in pairs if abs(o) > 1e-12]
            bias = sum(rel) / len(rel) if rel else None
            ratios = [h / l for l, h in zip(lo, hi) if l is not None and h is not None and l > 0]
            in_ci = [1 for o, l, h in zip(obs, lo, hi) if o is not None and l is not None and h is not None and l <= o <= h]
            tot_ci = sum(1 for o, l, h in zip(obs, lo, hi) if o is not None and l is not None and h is not None)
            entry: dict[str, Any] = {
                "n": len(pairs),
                "wape": round(wape, 4) if wape is not None else None,
                "bias": round(bias, 4) if bias is not None else None,
                "ci_cov": f"{sum(in_ci)}/{tot_ci}" if tot_ci else None,
                "median_pi_ratio": round(statistics.median(ratios), 2) if ratios else None,
            }
            if len(pairs) >= 3:
                ov = [o for o, _ in pairs]
                mv = [m for _, m in pairs]
                if statistics.mean(ov) > 0:
                    entry["obs_cv"] = round(statistics.stdev(ov) / statistics.mean(ov), 3)
                if statistics.mean(mv) > 0:
                    entry["mod_cv"] = round(statistics.stdev(mv) / statistics.mean(mv), 3)
                if max(ov) > 0:
                    entry["peak_ratio"] = round(max(mv) / max(ov), 3)
                if abs(ov[0]) > 1e-12 and abs(mv[0]) > 1e-12:
                    entry["obs_chg"] = round((ov[-1] - ov[0]) / abs(ov[0]), 3)
                    entry["mod_chg"] = round((mv[-1] - mv[0]) / abs(mv[0]), 3)
            cal_sum[k] = entry
        ledger["calibration_fit_summary"] = cal_sum
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(ledger, indent=2), encoding="utf-8")
    return out_path


def merge_specialist_issues(
    spec_objs: dict[str, dict[str, Any]],
    *,
    caps_high: tuple[tuple[str, int], ...] = (("math", 2), ("visual_cal", 1), ("policy_prose", 2)),
    max_total_high: int = 4,
    max_total_med: int = 2,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Deduplicate and priority-cap 3-way specialist findings to <=4 HIGH + <=2 MEDIUM."""
    high_issues: list[dict[str, Any]] = []
    med_chart_issues: list[dict[str, Any]] = []
    seen_claims: set[str] = set()
    for skey, cap_h in caps_high:
        added_h = 0
        for it in (spec_objs.get(skey, {}).get("critical_issues") or []):
            if not isinstance(it, dict):
                continue
            sig = re.sub(r"\W+", " ", str(it.get("claim") or "").lower()).strip()[:60]
            if not sig or sig in seen_claims:
                continue
            sev = str(it.get("severity") or "HIGH").upper()
            entry = {**it, "specialist": skey}
            if sev == "HIGH" and added_h < cap_h and len(high_issues) < max_total_high:
                seen_claims.add(sig)
                high_issues.append(entry)
                added_h += 1
            elif sev == "MEDIUM" and len(med_chart_issues) < max_total_med:
                seen_claims.add(sig)
                med_chart_issues.append(entry)
    return high_issues, med_chart_issues


def compute_exact_total_cost(stages: list[dict[str, Any]], builder_provider: str) -> tuple[float, float, float]:
    """Non-double-counted cost accounting: Claude --continue reports cumulative session cost,
    whereas standalone critics and Codex steps report per-call incremental cost."""
    builder_stages = [s for s in stages if "critic" not in str(s.get("stage", "")) or "repair" in str(s.get("stage", ""))]
    critic_stages = [s for s in stages if s not in builder_stages]
    if builder_provider == "claude":
        builder_cost = max((float(s.get("cost_usd") or 0.0) for s in builder_stages), default=0.0)
    else:
        builder_cost = sum(float(s.get("cost_usd") or 0.0) for s in builder_stages)
    critic_cost = sum(float(s.get("cost_usd") or 0.0) for s in critic_stages)
    return round(builder_cost, 4), round(critic_cost, 4), round(builder_cost + critic_cost, 4)


@dataclass
class V3Config:
    app_dir: Path
    log_dir: Path
    builder: str = "claude"
    builder_model: str = "claude-fable-5-2"
    critic: str = "codex"
    critic_model: str = "gpt-6.2-sol"
    mode: str = "standard"  # "standard" or "deep" (competing-hypothesis structural ensembles)
    compute_mode: str = "auto"  # "local", "auto", or "coiled"
    compute_cap_core_hours: float | None = None
    max_verify_repairs: int = 2
    enable_stage2a5_mech_gate: bool = True
    export_docx: bool = False
    repro_timeout_s: int = 420
    extra_pythonpath: str | None = None
    snapshot_dir: Path | None = None
    state_dir: Path | None = None
    launcher: str | None = None


class V3Orchestrator:
    """Executes the full 5-stage (+ Stage 2a.5) v3 pipeline with pluggable adapters for unit testing."""

    def __init__(
        self,
        config: V3Config,
        *,
        builder_runner: Callable[..., dict[str, Any]] | None = None,
        critic_runner: Callable[..., dict[str, Any]] | None = None,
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
        self._verify_runner = verify_runner
        self._stage_extra_env: dict[str, str] = {}
        self._builder_cum_cost_usd: float = 0.0
        self._builder_last_cap_usd: float = 0.0
        self.stages: list[dict[str, Any]] = []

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

    def _hash_locked_files(self) -> dict[str, str]:
        """Hash ALL verified files under model/, output/ (excluding publication_brief.*), data_collected/, and contract."""
        hashes: dict[str, str] = {}
        dc = self.app_dir / "decision_contract.yaml"
        if dc.is_file() and not dc.is_symlink():
            hashes["decision_contract.yaml"] = hashlib.sha256(dc.read_bytes()).hexdigest()
        for sub in ("model", "output", "data_collected"):
            base = self.app_dir / sub
            if not base.is_dir():
                continue
            for p in sorted(base.rglob("*")):
                if not p.is_file() or p.is_symlink() or "__pycache__" in p.parts:
                    continue
                if sub == "output" and p.name in ("publication_brief.md", "publication_brief.docx"):
                    continue
                rel = str(p.relative_to(self.app_dir)).replace("\\", "/")
                hashes[rel] = hashlib.sha256(p.read_bytes()).hexdigest()
        return hashes

    def _save_snapshot(self) -> None:
        """Atomically snapshot model/, output/, data_collected/, and decision_contract.yaml."""
        self.snap_dir.parent.mkdir(parents=True, exist_ok=True)
        staging = Path(tempfile.mkdtemp(prefix="v3_snap_tmp_", dir=str(self.snap_dir.parent)))
        try:
            for sub in ("model", "output", "data_collected"):
                src = self.app_dir / sub
                if src.is_dir():
                    shutil.copytree(src, staging / sub, symlinks=False)
            dc = self.app_dir / "decision_contract.yaml"
            if dc.is_file() and not dc.is_symlink():
                shutil.copy2(dc, staging / "decision_contract.yaml")
            old_snap = self.snap_dir.with_name(self.snap_dir.name + ".old")
            if old_snap.exists():
                shutil.rmtree(old_snap, ignore_errors=True)
            if self.snap_dir.exists():
                self.snap_dir.rename(old_snap)
            staging.rename(self.snap_dir)
            if old_snap.exists():
                shutil.rmtree(old_snap, ignore_errors=True)
        except Exception:
            shutil.rmtree(staging, ignore_errors=True)
            raise

    def _restore_snapshot(self) -> bool:
        if not self.snap_dir.is_dir():
            return False
        for sub in ("model", "output", "data_collected"):
            src = self.snap_dir / sub
            dst = self.app_dir / sub
            if src.is_dir():
                if dst.exists():
                    shutil.rmtree(dst, ignore_errors=True)
                shutil.copytree(src, dst, symlinks=False)
        dc = self.snap_dir / "decision_contract.yaml"
        if dc.is_file():
            shutil.copy2(dc, self.app_dir / "decision_contract.yaml")
        return True

    def _call_builder(self, tag: str, prompt: str, *, resume: bool, budget: float = 12.0, timeout_s: int = 2400) -> dict[str, Any]:
        lp = self.log_dir / f"{tag}.log"
        if self._builder_runner is not None:
            res = self._builder_runner(tag=tag, prompt=prompt, resume=resume, budget=budget, timeout_s=timeout_s)
        elif self.cfg.builder == "claude":
            res = run_claude(
                prompt,
                model=self.cfg.builder_model,
                cwd=self.app_dir,
                cfg_dir=self.state_dir / "claude_builder",
                log_path=lp,
                resume=resume,
                read_only=False,
                max_budget_usd=budget,
                timeout_s=timeout_s,
                extra_env=self._stage_extra_env or None,
            )
        else:
            res = run_codex(
                prompt,
                model=self.cfg.builder_model,
                cwd=self.app_dir,
                codex_home=self.state_dir / "codex_builder",
                log_path=lp,
                resume=resume,
                read_only=False,
                timeout_s=timeout_s,
                extra_env=self._stage_extra_env or None,
            )
        self.stages.append({"stage": tag, **{k: v for k, v in res.items() if k != "final_text"}})
        c_val = _to_float_safe(res.get("cost_usd"))
        if c_val is not None and c_val > 0.0:
            if self.cfg.builder == "claude":
                self._builder_cum_cost_usd = max(self._builder_cum_cost_usd, c_val)
            else:
                self._builder_cum_cost_usd += c_val
        return res

    def _call_critic(
        self,
        tag: str,
        prompt: str,
        *,
        images: list[str] | None = None,
        timeout_s: int = 900,
        budget: float = 4.0,
        home_suffix: str = "",
    ) -> dict[str, Any]:
        lp = self.log_dir / f"{tag}.log"
        if self._critic_runner is not None:
            res = self._critic_runner(tag=tag, prompt=prompt, images=images or [], timeout_s=timeout_s, budget=budget)
        elif self.cfg.critic == "codex":
            res = run_codex(
                prompt,
                model=self.cfg.critic_model,
                cwd=self.app_dir,
                codex_home=self.state_dir / f"codex_critic{home_suffix}",
                log_path=lp,
                resume=False,
                read_only=True,
                images=images,
                timeout_s=timeout_s,
            )
        else:
            res = run_claude(
                prompt,
                model=self.cfg.critic_model,
                cwd=self.app_dir,
                cfg_dir=self.state_dir / f"claude_critic{home_suffix}",
                log_path=lp,
                resume=False,
                read_only=True,
                max_budget_usd=budget,
                timeout_s=timeout_s,
            )
        self.stages.append({"stage": tag, **{k: v for k, v in res.items() if k != "final_text"}})
        return res

    def _run_verify(self, stage: str = "full") -> dict[str, Any]:
        if self._verify_runner is not None:
            return self._verify_runner(app_dir=self.app_dir, stage=stage)
        return verifier.verify_workspace(
            self.app_dir,
            stage=stage,
            run_repro=(stage == "full"),
            repro_timeout_s=self.cfg.repro_timeout_s,
            extra_pythonpath=self.cfg.extra_pythonpath,
        )

    def run(self, instruction: str) -> dict[str, Any]:
        """Run complete Stage 1 -> 2a -> 2a.5 -> 2b -> 3 -> 4a -> 4b -> 5 pipeline."""
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.state_dir.mkdir(parents=True, exist_ok=True)
        for sub in ("data_collected", "model", "output"):
            (self.app_dir / sub).mkdir(parents=True, exist_ok=True)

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

        try:
            return self._run_stages(
                instruction,
                t_start=t_start,
                is_deep=is_deep,
                budget_scale=budget_scale,
                comp_st=comp_st,
                cloud_addendum=cloud_addendum,
            )
        finally:
            self._stage_extra_env = {}
            if self._ephemeral_state and self.state_dir.exists():
                shutil.rmtree(self.state_dir, ignore_errors=True)

    def _run_stages(
        self,
        instruction: str,
        *,
        t_start: float,
        is_deep: bool,
        budget_scale: float,
        comp_st: dict[str, Any],
        cloud_addendum: str,
    ) -> dict[str, Any]:
        self._builder_cum_cost_usd = 0.0
        self._builder_last_cap_usd = 0.0
        # Stage 1: Primary Data Acquisition + Interactive Forensics + Scope Contract
        s1_prompt = STAGE1_PROMPT.format(instruction=instruction, app_dir=str(self.app_dir))
        if is_deep:
            s1_prompt += DEEP_STAGE1_ADDENDUM
        self._call_builder(
            "stage1_acquire_eda",
            s1_prompt,
            resume=False,
            budget=self._builder_cap(6.0, budget_scale, min_headroom=4.0),
            timeout_s=1800 if is_deep else 1500,
        )

        # Stage 2a: Mechanistic Model(s) + Calibration + Identifiability + Trial Replay + Plot
        s2a_prompt = STAGE2A_PROMPT + (DEEP_STAGE2A_ADDENDUM if is_deep else "") + cloud_addendum
        self._call_builder(
            "stage2a_model_calibrate",
            s2a_prompt,
            resume=True,
            budget=self._builder_cap(13.0, budget_scale, min_headroom=6.0),
            timeout_s=3600 if is_deep else 2400,
        )
        cal_rep = self._run_verify(stage="cal")
        prev_cal_timed_out = False
        for cal_i in range(1, 3):
            if cal_rep.get("ok"):
                break
            cal_fix_prompt = STAGE2A_REPAIR_PROMPT.format(verify_json=json.dumps(cal_rep, indent=2))
            if prev_cal_timed_out:
                cal_fix_prompt = (
                    "IMPORTANT RUNTIME GUARD: Your previous Stage-2a calibration repair TIMED OUT before finishing. "
                    "Immediately profile 1 likelihood batch and bound `amis_imis(..., max_wall_s=...)` (plus lighter "
                    "rolling-origin fold budgets) so the ENTIRE calibration script completes in <= 5 minutes before exiting!\n\n"
                    + cal_fix_prompt
                )
            cal_tmo = 1000 if (prev_cal_timed_out and cal_i >= 2) else (1800 if is_deep else 1200)
            cal_res = self._call_builder(
                f"stage2a_cal_repair_{cal_i}",
                cal_fix_prompt,
                resume=True,
                budget=self._builder_cap(15.0 + 2.5 * cal_i, budget_scale, min_headroom=4.0),
                timeout_s=cal_tmo,
            )
            prev_cal_timed_out = bool(cal_res.get("timed_out"))
            cal_rep = self._run_verify(stage="cal")

        # Stage 2a.5 (P1 Fix #5): Parallel Dual Pre-Policy Gate (Visual-Cal + Mechanistic/Benchmark)
        cal_imgs = self._find_output_pngs(cal_only=True)
        cal_vjson = json.dumps(cal_rep, indent=2)
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
            f_vis = ex.submit(
                self._call_critic,
                "stage2a_visual_cal_critic",
                CAL_VISUAL_CRITIC_PROMPT.format(instruction=instruction, verify_json=cal_vjson),
                images=cal_imgs,
                timeout_s=360,
                budget=2.0,
                home_suffix="_cal_vis",
            )
            f_mech = (
                ex.submit(
                    self._call_critic,
                    "stage2a5_mech_benchmark_critic",
                    STAGE2A_MECH_CRITIC_PROMPT.format(instruction=instruction, verify_json=cal_vjson)
                    + (DEEP_STAGE2A5_ADDENDUM if is_deep else ""),
                    images=[],
                    timeout_s=420 if is_deep else 360,
                    budget=2.5 if is_deep else 2.0,
                    home_suffix="_cal_mech",
                )
                if self.cfg.enable_stage2a5_mech_gate
                else None
            )
            cal_vis_res = f_vis.result()
            cal_mech_res = f_mech.result() if f_mech is not None else {"final_text": ""}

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
            if prev_cal_timed_out:
                pre_prompt = (
                    "IMPORTANT RUNTIME GUARD: An earlier calibration repair timed out. "
                    "Keep `calibrate.py` runtime <= 5 minutes using `amis_imis(..., max_wall_s=...)`.\n\n"
                    + pre_prompt
                )
            self._call_builder(
                "stage2a5_pre_policy_repair",
                pre_prompt,
                resume=True,
                budget=self._builder_cap(22.0, budget_scale, min_headroom=5.0),
                timeout_s=1800 if is_deep else 1500,
            )
            cal_rep = self._run_verify(stage="cal")

        # Stage 2b: Policy Counterfactuals, Paired PSA, Clean-Room reproduce.py & Working Report
        s2b_prompt = STAGE2B_PROMPT + (DEEP_STAGE2B_ADDENDUM if is_deep else "") + cloud_addendum
        self._call_builder(
            "stage2b_policy_report",
            s2b_prompt,
            resume=True,
            budget=self._builder_cap(28.0, budget_scale, min_headroom=8.0),
            timeout_s=3600 if is_deep else 2400,
        )

        # Stage 3: Full Deterministic Exit Verifier + up to N fast repairs + Monotonic Snapshot
        vrep = self._run_verify(stage="full")
        prev_v3_timed_out = False
        for rep_i in range(1, self.cfg.max_verify_repairs + 1):
            if vrep.get("ok"):
                break
            v3_prompt = STAGE3_REPAIR_PROMPT.format(verify_json=json.dumps(vrep, indent=2))
            if prev_v3_timed_out:
                v3_prompt = (
                    "IMPORTANT RUNTIME GUARD: Your previous verification repair timed out. "
                    "Vectorize slow loops, pass `max_wall_s=180` to `amis_imis`, and ensure `reproduce.py` finishes in <= 240s.\n\n"
                    + v3_prompt
                )
            v3_res = self._call_builder(
                f"stage3_verify_repair_{rep_i}",
                v3_prompt,
                resume=True,
                budget=self._builder_cap(30.0 + 3.0 * rep_i, budget_scale, min_headroom=5.0),
                timeout_s=900 if prev_v3_timed_out else 1500,
            )
            prev_v3_timed_out = bool(v3_res.get("timed_out"))
            vrep = self._run_verify(stage="full")

        if vrep.get("ok"):
            self._save_snapshot()

        # Stage 4a: 3-Way Parallel Cross-Family Specialist Auditors
        ledger_p = self.state_dir / "v3_study_ledger.json"
        write_study_ledger(self.app_dir, ledger_p)
        all_imgs = self._find_output_pngs(cal_only=False)
        vjson = json.dumps(vrep, indent=2)
        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:
            f_math = ex.submit(
                self._call_critic,
                "stage4a_critic_math",
                SPEC_MATH_PROMPT.format(instruction=instruction, verify_json=vjson, ledger_path=str(ledger_p)),
                images=[],
                timeout_s=480,
                home_suffix="_math",
            )
            f_vis = ex.submit(
                self._call_critic,
                "stage4a_critic_visual_cal",
                SPEC_VISUAL_CAL_PROMPT.format(instruction=instruction, verify_json=vjson, ledger_path=str(ledger_p)),
                images=all_imgs,
                timeout_s=480,
                home_suffix="_vis",
            )
            f_pol = ex.submit(
                self._call_critic,
                "stage4a_critic_policy_prose",
                SPEC_POLICY_PROSE_PROMPT.format(instruction=instruction, verify_json=vjson),
                images=[],
                timeout_s=480,
                home_suffix="_pol",
            )
            r_math, r_vis, r_pol = f_math.result(), f_vis.result(), f_pol.result()

        spec_objs: dict[str, dict[str, Any]] = {}
        for skey, sres in (("math", r_math), ("visual_cal", r_vis), ("policy_prose", r_pol)):
            spec_objs[skey] = _parse_critic_verdict(sres, skey)

        high_issues, med_chart_issues = merge_specialist_issues(spec_objs)
        merged_issues = high_issues + med_chart_issues
        any_revise = any(str(spec_objs[k].get("verdict") or "").upper() == "REVISE" for k in spec_objs)
        any_error = any(str(spec_objs[k].get("verdict") or "").upper() == "ERROR" for k in spec_objs)
        overall_crit_verdict = (
            "REVISE" if (any_revise and merged_issues) else ("ERROR" if any_error else "PASS")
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
            self._call_builder(
                "stage4a_critic_repair",
                STAGE4_REPAIR_PROMPT.format(
                    critique_json=json.dumps({"summary": crit_obj.get("summary"), "critical_issues": merged_issues}, indent=2)
                ),
                resume=True,
                budget=self._builder_cap(38.0, budget_scale, min_headroom=6.0),
                timeout_s=1800,
            )
            vrep = self._run_verify(stage="full")
            if not vrep.get("ok"):
                self._call_builder(
                    "stage4a_post_repair_verify_fix",
                    STAGE3_REPAIR_PROMPT.format(verify_json=json.dumps(vrep, indent=2)),
                    resume=True,
                    budget=self._builder_cap(41.0, budget_scale, min_headroom=4.0),
                    timeout_s=900,
                )
                vrep = self._run_verify(stage="full")
            if vrep.get("ok"):
                self._save_snapshot()
            elif self._restore_snapshot():
                vrep = self._run_verify(stage="full")

            # Stage 4b: Fast Post-Repair Sign-Off + Mandatory Post-Sync Verifier Re-Gate (P0 Fix #3)
            so_res = self._call_critic(
                "stage4b_critic_signoff",
                CRITIC_SIGNOFF_PROMPT.format(
                    prior_critique_json=json.dumps({"summary": crit_obj.get("summary"), "critical_issues": merged_issues}, indent=2),
                    verify_json=json.dumps(vrep, indent=2),
                ),
                images=self._find_output_pngs(cal_only=False)[:4],
                timeout_s=300,
                budget=2.0,
                home_suffix="_signoff",
            )
            signoff_obj = _parse_critic_verdict(so_res, "signoff")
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
                    timeout_s=900,
                )
                vrep = self._run_verify(stage="full")
                if not vrep.get("ok"):
                    self._call_builder(
                        "stage4b_post_sync_verify_fix",
                        STAGE3_REPAIR_PROMPT.format(verify_json=json.dumps(vrep, indent=2)),
                        resume=True,
                        budget=self._builder_cap(46.0, budget_scale, min_headroom=3.0),
                        timeout_s=600,
                    )
                    vrep = self._run_verify(stage="full")
                if vrep.get("ok"):
                    self._save_snapshot()
                elif self._restore_snapshot():
                    vrep = self._run_verify(stage="full")

        # Stage 5: Strictly Read-Only Human Publication Layer (IMRaD brief + full SHA-256 lock)
        # Gate publication strictly on verify_ok=True; unconditionally snapshot right before Stage 5!
        pub_brief_ok = False
        pub_brief_bytes = 0
        mutated_files: list[str] = []
        stage5_rejected_mutated = False
        docx_info: dict[str, int] | None = None
        if vrep.get("ok"):
            self._save_snapshot()
            pre_hashes = self._hash_locked_files()
            s5_prompt = STAGE5_PUBLISH_PROMPT + (DEEP_STAGE5_ADDENDUM if is_deep else "")
            self._call_builder(
                "stage5_publish_imrad",
                s5_prompt,
                resume=True,
                budget=self._builder_cap(49.0, budget_scale, min_headroom=4.0),
                timeout_s=600,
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
            elif pub_p.is_file():
                pub_brief_bytes = int(pub_p.stat().st_size)
                pub_brief_ok = pub_brief_bytes > 4000
                if pub_brief_ok and self.cfg.export_docx:
                    try:
                        docx_info = publish.convert_md_to_docx(pub_p, self.app_dir / "output" / "publication_brief.docx")
                    except Exception:
                        docx_info = None

        builder_cost, critic_cost, total_cost = compute_exact_total_cost(self.stages, self.cfg.builder)
        meta = {
            "version": "3.1.0" if is_deep else "3.0.0",
            "mode": self.cfg.mode,
            "launcher": self.cfg.launcher,
            "compute": comp_st,
            "builder": f"{self.cfg.builder}:{self.cfg.builder_model}",
            "critic": f"{self.cfg.critic}:{self.cfg.critic_model}",
            "total_seconds": round(time.monotonic() - t_start, 1),
            "builder_cost_usd": builder_cost,
            "critic_cost_usd": critic_cost,
            "total_cost_usd": total_cost,
            "total_input_tokens": sum(int(s.get("input_tokens") or 0) for s in self.stages),
            "total_cached_tokens": sum(int(s.get("cached_tokens") or 0) for s in self.stages),
            "total_output_tokens": sum(int(s.get("output_tokens") or 0) for s in self.stages),
            "cal_verify_ok": bool(cal_rep.get("ok")),
            "cal_visual_verdict": cal_vis_obj.get("verdict"),
            "cal_mech_verdict": cal_mech_obj.get("verdict"),
            "cal_pre_policy_n_high": len(pre_policy_high),
            "verify_ok": bool(vrep.get("ok")),
            "verify_hard_failures": vrep.get("hard_failures") or [],
            "verify_metrics": vrep.get("metrics") or {},
            "critic_verdict": crit_obj.get("verdict"),
            "critic_n_high": len(high_issues),
            "critic_n_med_chart": len(med_chart_issues),
            "critic_specialists": crit_obj.get("specialist_verdicts"),
            "signoff_verdict": signoff_obj.get("verdict"),
            "signoff_n_high": len(signoff_obj.get("critical_issues") or []),
            "stage5_pub_brief_ok": pub_brief_ok,
            "stage5_pub_brief_bytes": pub_brief_bytes,
            "stage5_mutated_files": mutated_files,
            "stage5_rejected_mutated": stage5_rejected_mutated,
            "stage5_docx": docx_info,
            "stages": self.stages,
        }
        meta_txt = json.dumps(meta, indent=2)
        (self.app_dir / "v3_run_meta.json").write_text(meta_txt, encoding="utf-8")
        (self.log_dir / "v3_run_meta.json").write_text(meta_txt, encoding="utf-8")
        return meta
