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
import hashlib
import inspect
import json
import math
import os
import re
import shutil
import statistics
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from v3 import publish, verifier
from v3.adapters import run_claude, run_codex
from v3.adapters.codex_cli import DEFAULT_CODEX_FALLBACK_MODEL, DEFAULT_CODEX_MODEL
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
    STAGE15_PHYSICS_CRITIQUE_PROMPT,
    STAGE15_PHYSICS_MEMO_PROMPT,
    STAGE1_PROMPT,
    STAGE2A_AUTOPSY_PROMPT,
    STAGE2A_BOXLOOP_V2_PROMPT,
    STAGE2A_CONSORTIUM_CHARTER_PROMPT,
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


def _score_single_prototype(work_dir: Path, label: str) -> dict[str, Any]:
    """Deterministically score a single isolated consortium prototype strictly on pre-holdout rows (zero holdout access)."""
    out_d = work_dir / "output"
    model_d = work_dir / "model"
    entry: dict[str, Any] = {
        "charter": label,
        "work_dir": str(work_dir),
        "model_py_files": sorted(p.name for p in model_d.glob("*.py")) if model_d.is_dir() else [],
        "diagnostics_present": False,
        "fit_csv_present": False,
        "diagnostic_png": None,
        "pre_holdout_metrics": {},
        "reported_diagnostics": {},
    }
    diag_p = out_d / "prototype_diagnostics.json"
    if diag_p.is_file():
        try:
            entry["reported_diagnostics"] = json.loads(diag_p.read_text(encoding="utf-8", errors="replace"))
            entry["diagnostics_present"] = True
        except Exception:
            pass
    png_p = out_d / "fit_diagnostic.png"
    if not png_p.is_file() and out_d.is_dir():
        cands = sorted(out_d.glob("*.png"))
        png_p = cands[0] if cands else png_p
    if png_p.is_file():
        entry["diagnostic_png"] = str(png_p)

    fit_p = out_d / "prototype_fit.csv"
    if fit_p.is_file():
        entry["fit_csv_present"] = True
        train_pairs: list[tuple[float, float]] = []
        roll_pairs: list[tuple[float, float]] = []
        in_ci = 0
        tot_ci = 0
        skipped_holdout = 0
        try:
            with fit_p.open(encoding="utf-8", errors="replace") as f:
                for row in csv.DictReader(f):
                    sp = (row.get("split") or "").strip().lower()
                    # Hard structural zero-leakage guard: never score holdout/test rows during bake-off
                    if "holdout" in sp or "test" in sp:
                        skipped_holdout += 1
                        continue
                    obs = _to_float_safe(row.get("observed"))
                    mod = _to_float_safe(row.get("modeled"))
                    if obs is None or mod is None:
                        continue
                    lo = _to_float_safe(row.get("ci_low") or row.get("modeled_low"))
                    hi = _to_float_safe(row.get("ci_high") or row.get("modeled_high"))
                    if "roll" in sp or "fold" in sp or "oos" in sp:
                        roll_pairs.append((obs, mod))
                    else:
                        train_pairs.append((obs, mod))
                        if lo is not None and hi is not None:
                            tot_ci += 1
                            if lo <= obs <= hi:
                                in_ci += 1
        except Exception:
            pass

        pm: dict[str, Any] = {
            "n_train_rows": len(train_pairs),
            "n_rolling_rows": len(roll_pairs),
            "skipped_holdout_rows": skipped_holdout,
        }
        if train_pairs:
            ov = [o for o, _ in train_pairs]
            mv = [m for _, m in train_pairs]
            s_obs = sum(abs(o) for o in ov)
            pm["train_wape"] = round(sum(abs(m - o) for o, m in train_pairs) / s_obs, 4) if s_obs > 0 else None
            mean_o = statistics.mean(ov)
            ss_tot = sum((o - mean_o) ** 2 for o in ov)
            ss_res = sum((o - m) ** 2 for o, m in train_pairs)
            pm["train_r2"] = round(1.0 - ss_res / ss_tot, 4) if ss_tot > 1e-12 else None
            if max(ov) > 0:
                pm["train_peak_ratio"] = round(max(mv) / max(ov), 3)
            pos_o = [o for o in ov if o > 0]
            pos_m = [m for m in mv if m > 0]
            if pos_o:
                pm["obs_amplitude_ratio"] = round(max(pos_o) / max(min(pos_o), 1e-9), 2)
            if pos_m:
                pm["mod_amplitude_ratio"] = round(max(pos_m) / max(min(pos_m), 1e-9), 2)
            if tot_ci > 0:
                pm["train_ci_cov"] = round(in_ci / tot_ci, 3)
        if roll_pairs:
            s_ro = sum(abs(o) for o, _ in roll_pairs)
            pm["rolling_wape"] = round(sum(abs(m - o) for o, m in roll_pairs) / s_ro, 4) if s_ro > 0 else None
        entry["pre_holdout_metrics"] = pm
    return entry


def score_consortium_prototypes(work_a: Path, work_b: Path) -> dict[str, Any]:
    """Compile a deterministic, strictly pre-holdout free-run bake-off scoreboard for Team A vs Team B."""
    sa = _score_single_prototype(work_a, "A")
    sb = _score_single_prototype(work_b, "B")
    imgs = [p for p in (sa.get("diagnostic_png"), sb.get("diagnostic_png")) if p]
    return {"A": sa, "B": sb, "diagnostic_images": imgs}


def compute_exact_total_cost(stages: list[dict[str, Any]], builder_provider: str) -> tuple[float, float, float]:
    """Non-double-counted, multi-session-aware cost accounting:
    - Claude `--continue` reports cumulative cost per session_id -> take max(cost_usd) per distinct
      cumulative session_id and sum across distinct sessions (e.g. Stage 1, Thread A, Box's Loop v2).
    - Standalone critics and incremental/Codex calls report per-call cost -> sum directly.
    - Fully backward-compatible when legacy stage dicts omit `session_id`/`role`."""
    has_session_meta = any("session_id" in s or "role" in s for s in stages)
    if not has_session_meta:
        builder_stages = [
            s for s in stages
            if ("critic" not in str(s.get("stage", "")) and "autopsy" not in str(s.get("stage", "")))
            or "repair" in str(s.get("stage", ""))
        ]
        critic_stages = [s for s in stages if s not in builder_stages]
        if builder_provider == "claude":
            builder_cost = max((float(s.get("cost_usd") or 0.0) for s in builder_stages), default=0.0)
        else:
            builder_cost = sum(float(s.get("cost_usd") or 0.0) for s in builder_stages)
        critic_cost = sum(float(s.get("cost_usd") or 0.0) for s in critic_stages)
        return round(builder_cost, 4), round(critic_cost, 4), round(builder_cost + critic_cost, 4)

    cum_max: dict[tuple[str, str], float] = {}
    inc_sum: dict[str, float] = {"builder": 0.0, "critic": 0.0}
    for s in stages:
        st_name = str(s.get("stage", ""))
        role = str(s.get("role") or (
            "critic" if (("critic" in st_name or "autopsy" in st_name) and "repair" not in st_name) else "builder"
        ))
        if role not in ("builder", "critic"):
            role = "builder"
        cost = float(s.get("cost_usd") or 0.0)
        if s.get("cumulative_session") and s.get("session_id"):
            key = (role, str(s["session_id"]))
            cum_max[key] = max(cum_max.get(key, 0.0), cost)
        else:
            inc_sum[role] += cost
    builder_cost = inc_sum["builder"] + sum(v for (r, _), v in cum_max.items() if r == "builder")
    critic_cost = inc_sum["critic"] + sum(v for (r, _), v in cum_max.items() if r == "critic")
    return round(builder_cost, 4), round(critic_cost, 4), round(builder_cost + critic_cost, 4)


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
    consortium_timeout_s: int = 1200
    enable_consortium_b_fallback: bool = True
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
        self._builder_last_cap_usd: float = 0.0
        self._stages_lock = threading.Lock()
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

    @staticmethod
    def _runner_accepts_kw(fn: Callable[..., Any], kw: str) -> bool:
        try:
            sig = inspect.signature(fn)
            if kw in sig.parameters:
                return True
            return any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
        except (TypeError, ValueError):
            return False

    @staticmethod
    def _with_stage_clock_header(tag: str, prompt: str, *, timeout_s: int, deadline_epoch: int) -> str:
        """Prepend explicit wall-clock budget awareness so builder stages wrap up cleanly before SIGTERM."""
        if timeout_s < 300:
            return prompt
        tmo_min = max(1, int(round(timeout_s / 60.0)))
        is_repair = "repair" in tag or "fix" in tag
        extra = (
            " Cap this repair pass at <= 2 focused edit-then-run cycles so updated outputs are written before exit."
            if is_repair
            else ""
        )
        hdr = (
            f"[STAGE CLOCK BUDGET: {tmo_min} min hard limit (`V3_STAGE_DEADLINE_EPOCH={deadline_epoch}`, "
            f"`V3_STAGE_TIMEOUT_S={timeout_s}`). Check remaining seconds before starting any heavy script; "
            f"stop exploratory tweaks with >= 5 min left so your final script finishes and writes outputs cleanly before SIGTERM.{extra}]\n\n"
        )
        return hdr + prompt

    def _call_builder(
        self,
        tag: str,
        prompt: str,
        *,
        resume: bool,
        budget: float = 12.0,
        timeout_s: int = 2400,
        cwd: Path | None = None,
        cfg_dir_override: Path | None = None,
        session_id: str = "builder_main",
        track_main_cap: bool = True,
    ) -> dict[str, Any]:
        lp = self.log_dir / f"{tag}.log"
        run_cwd = (cwd or self.app_dir).resolve()
        deadline_epoch = int(time.time() + timeout_s)
        stage_env = dict(self._stage_extra_env)
        stage_env.update({
            "V3_STAGE_TAG": tag,
            "V3_STAGE_TIMEOUT_S": str(int(timeout_s)),
            "V3_STAGE_DEADLINE_EPOCH": str(deadline_epoch),
        })
        clocked_prompt = self._with_stage_clock_header(
            tag, prompt, timeout_s=int(timeout_s), deadline_epoch=deadline_epoch
        )
        if self._builder_runner is not None:
            kw: dict[str, Any] = {
                "tag": tag,
                "prompt": clocked_prompt,
                "resume": resume,
                "budget": budget,
                "timeout_s": timeout_s,
            }
            if cwd is not None and self._runner_accepts_kw(self._builder_runner, "cwd"):
                kw["cwd"] = run_cwd
            if self._runner_accepts_kw(self._builder_runner, "extra_env"):
                kw["extra_env"] = stage_env
            res = self._builder_runner(**kw)
        elif self.cfg.builder == "claude":
            res = run_claude(
                clocked_prompt,
                model=self.cfg.builder_model,
                cwd=run_cwd,
                cfg_dir=cfg_dir_override or (self.state_dir / "claude_builder"),
                log_path=lp,
                resume=resume,
                read_only=False,
                max_budget_usd=budget,
                timeout_s=timeout_s,
                extra_env=stage_env,
            )
        else:
            res = run_codex(
                clocked_prompt,
                model=self.cfg.builder_model,
                fallback_model=self.cfg.critic_fallback_model if self.cfg.builder == "codex" else None,
                cwd=run_cwd,
                codex_home=cfg_dir_override or (self.state_dir / "codex_builder"),
                log_path=lp,
                resume=resume,
                read_only=False,
                timeout_s=timeout_s,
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
                    self._builder_cum_cost_usd = max(self._builder_cum_cost_usd, c_val)
                else:
                    self._builder_cum_cost_usd += c_val
        return res

    def _call_peer_builder(
        self,
        tag: str,
        prompt: str,
        *,
        cwd: Path,
        budget: float = 8.0,
        timeout_s: int = 1500,
        session_id: str = "consortium_B",
    ) -> dict[str, Any]:
        """Run an isolated opposite-family (critic-provider) builder thread with write access in `cwd`."""
        lp = self.log_dir / f"{tag}.log"
        run_cwd = cwd.resolve()
        peer_provider = self.cfg.critic
        deadline_epoch = int(time.time() + timeout_s)
        stage_env = dict(self._stage_extra_env)
        stage_env.update({
            "V3_STAGE_TAG": tag,
            "V3_STAGE_TIMEOUT_S": str(int(timeout_s)),
            "V3_STAGE_DEADLINE_EPOCH": str(deadline_epoch),
        })
        clocked_prompt = self._with_stage_clock_header(
            tag, prompt, timeout_s=int(timeout_s), deadline_epoch=deadline_epoch
        )
        if self._peer_runner is not None:
            kw: dict[str, Any] = {"tag": tag, "prompt": clocked_prompt, "budget": budget, "timeout_s": timeout_s}
            if self._runner_accepts_kw(self._peer_runner, "cwd"):
                kw["cwd"] = run_cwd
            if self._runner_accepts_kw(self._peer_runner, "extra_env"):
                kw["extra_env"] = stage_env
            res = self._peer_runner(**kw)
        elif self._builder_runner is not None:
            # Test safety: when only builder_runner is mocked, never shell out to live external CLIs
            kw = {"tag": tag, "prompt": clocked_prompt, "resume": False, "budget": budget, "timeout_s": timeout_s}
            if self._runner_accepts_kw(self._builder_runner, "cwd"):
                kw["cwd"] = run_cwd
            res = self._builder_runner(**kw)
        elif peer_provider == "codex":
            res = run_codex(
                clocked_prompt,
                model=self.cfg.critic_model,
                fallback_model=self.cfg.critic_fallback_model,
                cwd=run_cwd,
                codex_home=self.state_dir / f"codex_{session_id}",
                log_path=lp,
                resume=False,
                read_only=False,
                timeout_s=timeout_s,
                extra_env=stage_env,
            )
        else:
            res = run_claude(
                clocked_prompt,
                model=self.cfg.critic_model,
                cwd=run_cwd,
                cfg_dir=self.state_dir / f"claude_{session_id}",
                log_path=lp,
                resume=False,
                read_only=False,
                max_budget_usd=budget,
                timeout_s=timeout_s,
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
                fallback_model=self.cfg.critic_fallback_model,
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
        self._record_stage(
            tag,
            res,
            role="critic",
            session_id=f"critic_{tag}",
            cumulative_session=False,
        )
        return res

    def _prepare_consortium_workspace(self, work_dir: Path) -> None:
        """Create an isolated prototype sandbox copying frozen Stage 1 inputs (zero cross-thread visibility)."""
        if work_dir.exists():
            shutil.rmtree(work_dir, ignore_errors=True)
        (work_dir / "model").mkdir(parents=True, exist_ok=True)
        (work_dir / "output").mkdir(parents=True, exist_ok=True)
        src_data = self.app_dir / "data_collected"
        if src_data.is_dir():
            shutil.copytree(src_data, work_dir / "data_collected", symlinks=False)
        else:
            (work_dir / "data_collected").mkdir(parents=True, exist_ok=True)
        dc = self.app_dir / "decision_contract.yaml"
        if dc.is_file() and not dc.is_symlink():
            shutil.copy2(dc, work_dir / "decision_contract.yaml")
        memo_c = self.app_dir / "model" / "physics_memo_critiqued.md"
        if memo_c.is_file() and not memo_c.is_symlink():
            shutil.copy2(memo_c, work_dir / "model" / "physics_memo_critiqued.md")

    def _run_consortium_and_autopsy(
        self,
        instruction: str,
        *,
        is_deep: bool,
        budget_scale: float,
    ) -> tuple[Path, Path, dict[str, Any], dict[str, Any], int, bool]:
        """Execute Stage 1.5 (Physics Memo + Cross-Family Critique) -> Stage 2a-Parallel (Charter A || Charter B)
        -> Pre-Holdout Free-Run Bake-Off -> Multimodal Cross-Family Mechanism Autopsy."""
        # Stage 1.5a: Pre-Code Physics & Formulation Memo (resumes Stage 1 builder session)
        self._call_builder(
            "stage15_physics_memo",
            STAGE15_PHYSICS_MEMO_PROMPT,
            resume=True,
            budget=self._builder_cap(9.0, budget_scale, min_headroom=3.5),
            timeout_s=600,
            session_id="builder_s1",
            track_main_cap=True,
        )

        # Stage 1.5b: Read-Only Cross-Family Pre-Code Physics Critique
        phys_res = self._call_critic(
            "stage15_physics_critic",
            STAGE15_PHYSICS_CRITIQUE_PROMPT.format(instruction=instruction),
            images=[],
            timeout_s=360,
            budget=2.0,
            home_suffix="_phys",
        )
        phys_obj = _parse_critic_verdict(phys_res, "physics_memo")
        (self.app_dir / "model" / "physics_critique.json").write_text(
            json.dumps(phys_obj, indent=2), encoding="utf-8"
        )
        raw_memo_p = self.app_dir / "model" / "physics_memo.md"
        raw_memo_txt = (
            raw_memo_p.read_text(encoding="utf-8", errors="replace")
            if raw_memo_p.is_file()
            else "# Pre-Code Physics Memo\n(No physics_memo.md emitted; follow decision_contract.yaml and data_forensics.md.)\n"
        )
        critiqued_memo = (
            raw_memo_txt.rstrip()
            + "\n\n---\n\n## Independent Cross-Family Pre-Code Physics Critique\n"
            + f"**Verdict:** `{phys_obj.get('verdict', 'UNKNOWN')}`\n\n"
            + f"**Summary:** {phys_obj.get('summary', '')}\n\n"
            + "```json\n"
            + json.dumps(phys_obj, indent=2)
            + "\n```\n"
        )
        (self.app_dir / "model" / "physics_memo_critiqued.md").write_text(critiqued_memo, encoding="utf-8")

        # Stage 2a-Parallel: Isolated Cross-Family Prototype Exploration (Team A || Team B)
        cons_root = self.state_dir / "consortium"
        work_a = cons_root / "work_A"
        work_b = cons_root / "work_B"
        self._prepare_consortium_workspace(work_a)
        self._prepare_consortium_workspace(work_b)

        prompt_a = STAGE2A_CONSORTIUM_CHARTER_PROMPT.format(
            charter_label="A",
            charter_name="Charter A",
            work_dir=str(work_a),
            instruction=instruction,
        )
        prompt_b = STAGE2A_CONSORTIUM_CHARTER_PROMPT.format(
            charter_label="B",
            charter_name="Charter B",
            work_dir=str(work_b),
            instruction=instruction,
        )
        cons_tmo = max(300, int(self.cfg.consortium_timeout_s))
        proto_budget = round(6.5 * budget_scale, 2)
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
            f_a = ex.submit(
                self._call_builder,
                "stage2a_consortium_A",
                prompt_a,
                resume=False,
                budget=proto_budget,
                timeout_s=cons_tmo,
                cwd=work_a,
                cfg_dir_override=self.state_dir / f"{self.cfg.builder}_consortium_A",
                session_id="consortium_A",
                track_main_cap=False,
            )
            f_b = ex.submit(
                self._call_peer_builder,
                "stage2a_consortium_B",
                prompt_b,
                cwd=work_b,
                budget=proto_budget,
                timeout_s=cons_tmo,
                session_id="consortium_B",
            )
            f_a.result()
            f_b.result()

        # Automatic fresh-context builder fallback if external Team B emitted zero prototype artifacts
        b_has_artifacts = bool(
            (work_b / "output" / "prototype_fit.csv").is_file()
            or ((work_b / "model").is_dir() and any((work_b / "model").glob("*.py")))
        )
        consortium_b_fallback_used = False
        if not b_has_artifacts and self.cfg.enable_consortium_b_fallback:
            print(
                "[v3] consortium Team B emitted 0 prototype files; running isolated fresh-context "
                f"{self.cfg.builder} Charter B fallback...",
                flush=True,
            )
            consortium_b_fallback_used = True
            self._call_builder(
                "stage2a_consortium_B_fallback",
                prompt_b
                + "\n\nIMPORTANT: Build Charter B cleanly from scratch as a genuinely distinct mechanistic "
                "alternative to Charter A (isolated workspace; zero shared state with Charter A).",
                resume=False,
                budget=proto_budget,
                timeout_s=cons_tmo,
                cwd=work_b,
                cfg_dir_override=self.state_dir / f"{self.cfg.builder}_consortium_B_fallback",
                session_id="consortium_B_fallback",
                track_main_cap=False,
            )

        # Deterministic Pre-Holdout Free-Run Bake-Off
        bakeoff = score_consortium_prototypes(work_a, work_b)
        bakeoff_txt = json.dumps(bakeoff, indent=2)
        (self.app_dir / "model" / "consortium_bakeoff.json").write_text(bakeoff_txt, encoding="utf-8")

        # Archive bake-off diagnostics & images into log_dir/consortium/ (never auth files!)
        arch_dir = self.log_dir / "consortium"
        arch_dir.mkdir(parents=True, exist_ok=True)
        (arch_dir / "consortium_bakeoff.json").write_text(bakeoff_txt, encoding="utf-8")
        (arch_dir / "physics_memo_critiqued.md").write_text(critiqued_memo, encoding="utf-8")
        for lbl, wd in (("A", work_a), ("B", work_b)):
            png_s = bakeoff.get(lbl, {}).get("diagnostic_png")
            if png_s and Path(png_s).is_file():
                try:
                    shutil.copy2(png_s, arch_dir / f"prototype_{lbl}_fit_diagnostic.png")
                except OSError:
                    pass

        # Multimodal Cross-Family Mechanism Autopsy
        autopsy_imgs = [p for p in (bakeoff.get("diagnostic_images") or []) if Path(p).is_file()][:4]
        autopsy_res = self._call_critic(
            "stage2a_mechanism_autopsy",
            STAGE2A_AUTOPSY_PROMPT.format(
                instruction=instruction,
                bakeoff_json=bakeoff_txt,
                work_a_dir=str(work_a),
                work_b_dir=str(work_b),
            ),
            images=autopsy_imgs,
            timeout_s=480,
            budget=2.5,
            home_suffix="_autopsy",
        )
        autopsy_md = (autopsy_res.get("final_text") or "").strip()
        if not autopsy_md:
            autopsy_md = (
                "# Mechanism Autopsy (Fallback)\n"
                "Cross-family autopsy returned empty output; synthesize the strongest pre-holdout free-run "
                "physics from Team A and Team B while honoring `model/physics_memo_critiqued.md`.\n"
            )
        (self.app_dir / "model" / "mechanism_autopsy.md").write_text(autopsy_md + "\n", encoding="utf-8")
        (arch_dir / "mechanism_autopsy.md").write_text(autopsy_md + "\n", encoding="utf-8")
        return work_a, work_b, phys_obj, bakeoff, len(autopsy_md.encode("utf-8")), consortium_b_fallback_used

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
        use_consortium = (
            bool(self.cfg.consortium_boxloop)
            if self.cfg.consortium_boxloop is not None
            else is_deep
        )
        s1_session = "builder_s1" if use_consortium else "builder_main"
        s2_session = "builder_s2" if use_consortium else "builder_main"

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
            session_id=s1_session,
        )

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
            s2a_resume = True

        # Stage 2a: Mechanistic Model(s) (or Box's Loop Model v2) + Calibration + Identifiability + Trial Replay + Plot
        s2a_res = self._call_builder(
            "stage2a_model_calibrate",
            s2a_prompt,
            resume=s2a_resume,
            budget=self._builder_cap(13.0, budget_scale, min_headroom=6.0),
            timeout_s=3600 if is_deep else 2400,
            session_id=s2_session,
        )
        cal_rep = self._run_verify(stage="cal")
        prev_cal_timed_out = bool(s2a_res.get("timed_out"))
        for cal_i in range(1, 3):
            if cal_rep.get("ok"):
                break
            cal_fix_prompt = STAGE2A_REPAIR_PROMPT.format(verify_json=json.dumps(cal_rep, indent=2))
            if prev_cal_timed_out:
                cal_fix_prompt = (
                    "IMPORTANT RUNTIME GUARD & CONTINUATION HANDOFF: Your previous Stage-2a pass TIMED OUT mid-flight "
                    "after editing files on disk. Inspect the edits you ALREADY made in `model/` first, run the calibration "
                    "script immediately (bounding `amis_imis(..., max_wall_s=120)` and rolling-origin folds so the ENTIRE "
                    "script finishes in <= 4 minutes), and do NOT start a fresh redesign!\n\n"
                    + cal_fix_prompt
                )
            cal_tmo = 900 if (prev_cal_timed_out and cal_i >= 2) else (1500 if is_deep else 1200)
            cal_res = self._call_builder(
                f"stage2a_cal_repair_{cal_i}",
                cal_fix_prompt,
                resume=True,
                budget=self._builder_cap(15.0 + 2.5 * cal_i, budget_scale, min_headroom=4.0),
                timeout_s=cal_tmo,
                session_id=s2_session,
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
                    "IMPORTANT RUNTIME GUARD & CONTINUATION HANDOFF: An earlier calibration pass timed out mid-flight. "
                    "Inspect existing `model/` edits first, bound `amis_imis(..., max_wall_s=120)` so `calibrate.py` "
                    "completes in <= 4 minutes, and cap this repair at <= 2 focused edit-run cycles.\n\n"
                    + pre_prompt
                )
            pre_res = self._call_builder(
                "stage2a5_pre_policy_repair",
                pre_prompt,
                resume=True,
                budget=self._builder_cap(22.0, budget_scale, min_headroom=5.0),
                timeout_s=1500 if is_deep else 1200,
                session_id=s2_session,
            )
            prev_cal_timed_out = bool(pre_res.get("timed_out"))
            cal_rep = self._run_verify(stage="cal")

        # Stage 2b: Policy Counterfactuals, Paired PSA, Clean-Room reproduce.py & Working Report
        s2b_prompt = STAGE2B_PROMPT + (DEEP_STAGE2B_ADDENDUM if is_deep else "") + cloud_addendum
        self._call_builder(
            "stage2b_policy_report",
            s2b_prompt,
            resume=True,
            budget=self._builder_cap(28.0, budget_scale, min_headroom=8.0),
            timeout_s=3600 if is_deep else 2400,
            session_id=s2_session,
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
                    "IMPORTANT RUNTIME GUARD & CONTINUATION HANDOFF: Your previous verification repair TIMED OUT mid-flight "
                    "after editing files on disk. Inspect the edits you ALREADY made first, bound `amis_imis(..., max_wall_s=120)`, "
                    "and run `model/reproduce.py` immediately (<= 240s) rather than restarting a fresh redesign.\n\n"
                    + v3_prompt
                )
            v3_res = self._call_builder(
                f"stage3_verify_repair_{rep_i}",
                v3_prompt,
                resume=True,
                budget=self._builder_cap(30.0 + 3.0 * rep_i, budget_scale, min_headroom=5.0),
                timeout_s=900 if prev_v3_timed_out else 1500,
                session_id=s2_session,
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
            s4a_res = self._call_builder(
                "stage4a_critic_repair",
                STAGE4_REPAIR_PROMPT.format(
                    critique_json=json.dumps({"summary": crit_obj.get("summary"), "critical_issues": merged_issues}, indent=2)
                ),
                resume=True,
                budget=self._builder_cap(38.0, budget_scale, min_headroom=6.0),
                timeout_s=1500,
                session_id=s2_session,
            )
            vrep = self._run_verify(stage="full")
            if not vrep.get("ok"):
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
                    timeout_s=900,
                    session_id=s2_session,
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
                    session_id=s2_session,
                )
                vrep = self._run_verify(stage="full")
                if not vrep.get("ok"):
                    self._call_builder(
                        "stage4b_post_sync_verify_fix",
                        STAGE3_REPAIR_PROMPT.format(verify_json=json.dumps(vrep, indent=2)),
                        resume=True,
                        budget=self._builder_cap(46.0, budget_scale, min_headroom=3.0),
                        timeout_s=600,
                        session_id=s2_session,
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
            "version": "3.4.2",
            "mode": self.cfg.mode,
            "consortium_enabled": use_consortium,
            "consortium_b_fallback_used": consortium_b_fallback_used,
            "physics_critic_verdict": phys_crit_obj.get("verdict"),
            "consortium_autopsy_bytes": autopsy_bytes,
            "consortium_bakeoff": consortium_bakeoff,
            "launcher": self.cfg.launcher,
            "compute": comp_st,
            "builder": f"{self.cfg.builder}:{self.cfg.builder_model}",
            "critic": f"{self.cfg.critic}:{self.cfg.critic_model}",
            "critic_fallback_model": self.cfg.critic_fallback_model,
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
