"""Stage 1.5 Pre-Code Physics Memo, Parallel Cross-Family Consortium Bake-Off, and Multimodal Mechanism Autopsy."""
from __future__ import annotations

import concurrent.futures
import csv
import json
import shutil
import statistics
from pathlib import Path
from typing import Any

from v3 import verifier
from v3.prompts import (
    STAGE15_PHYSICS_CRITIQUE_PROMPT,
    STAGE15_PHYSICS_MEMO_PROMPT,
    STAGE2A_AUTOPSY_PROMPT,
    STAGE2A_CONSORTIUM_CHARTER_PROMPT,
)
from v3.snapshots import _ignore_symlinks, _parse_critic_verdict, _to_float_safe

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
                    # P1-8 Fix: Hard structural zero-leakage guard using canonical verifier holdout aliases/tokens
                    if sp in verifier.HOLDOUT_SPLIT_ALIASES or any(tok in sp for tok in verifier.HOLDOUT_SPLIT_TOKENS):
                        skipped_holdout += 1
                        continue
                    obs = _to_float_safe(row.get("observed"))
                    mod = _to_float_safe(row.get("modeled"))
                    if obs is None or mod is None:
                        continue
                    lo = _to_float_safe(row.get("ci_low") or row.get("modeled_low"))
                    hi = _to_float_safe(row.get("ci_high") or row.get("modeled_high"))
                    if "roll" in sp or "fold" in sp or "backtest" in sp or sp == "cv" or sp.startswith("cv_"):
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


def _prototype_has_usable_artifacts(work_dir: Path) -> bool:
    """Return True only when a consortium thread emitted usable prototype fit/diagnostic data (not an empty stub)."""
    fit_p = work_dir / "output" / "prototype_fit.csv"
    if fit_p.is_file() and fit_p.stat().st_size > 20:
        n_valid = 0
        try:
            with fit_p.open(encoding="utf-8", errors="replace") as fh:
                for row in csv.DictReader(fh):
                    if _to_float_safe(row.get("observed")) is not None and _to_float_safe(row.get("modeled")) is not None:
                        n_valid += 1
                        if n_valid >= 2:
                            return True
        except OSError:
            pass
    diag_p = work_dir / "output" / "prototype_diagnostics.json"
    model_d = work_dir / "model"
    has_nonempty_py = model_d.is_dir() and any(
        p.is_file() and not p.is_symlink() and p.stat().st_size >= 200 for p in model_d.glob("*.py")
    )
    if has_nonempty_py and diag_p.is_file() and diag_p.stat().st_size > 10:
        try:
            obj = json.loads(diag_p.read_text(encoding="utf-8", errors="replace"))
            if isinstance(obj, dict) and obj:
                return True
        except Exception:
            pass
    return False


def prepare_consortium_workspace(app_dir: Path, work_dir: Path) -> None:
    """Create an isolated prototype sandbox copying frozen Stage 1 inputs (zero cross-thread visibility)."""
    if work_dir.exists():
        shutil.rmtree(work_dir, ignore_errors=True)
    (work_dir / "model").mkdir(parents=True, exist_ok=True)
    (work_dir / "output").mkdir(parents=True, exist_ok=True)
    src_data = app_dir / "data_collected"
    if src_data.is_dir() and not src_data.is_symlink():
        shutil.copytree(
            src_data,
            work_dir / "data_collected",
            symlinks=False,
            ignore_dangling_symlinks=True,
            ignore=_ignore_symlinks,
        )
    else:
        (work_dir / "data_collected").mkdir(parents=True, exist_ok=True)
    dc = app_dir / "decision_contract.yaml"
    if dc.is_file() and not dc.is_symlink():
        shutil.copy2(dc, work_dir / "decision_contract.yaml")
    memo_c = app_dir / "model" / "physics_memo_critiqued.md"
    if memo_c.is_file() and not memo_c.is_symlink():
        shutil.copy2(memo_c, work_dir / "model" / "physics_memo_critiqued.md")


def run_consortium_and_autopsy(
    orch: Any,
    instruction: str,
    *,
    is_deep: bool,
    budget_scale: float,
) -> tuple[Path, Path, dict[str, Any], dict[str, Any], int, bool]:
    """Execute Stage 1.5 (Physics Memo + Cross-Family Critique) -> Stage 2a-Parallel (Charter A || Charter B)
    -> Pre-Holdout Free-Run Bake-Off -> Multimodal Cross-Family Mechanism Autopsy."""
    # Stage 1.5a: Pre-Code Physics & Formulation Memo (fresh post-seal session so Stage-1 holdout memory never leaks!)
    orch._call_builder(
        "stage15_physics_memo",
        instruction + "\n\n" + STAGE15_PHYSICS_MEMO_PROMPT,
        resume=False,
        budget=orch._builder_cap(9.0, budget_scale, min_headroom=3.5),
        session_id="builder_s15_sealed",
        track_main_cap=True,
    )

    # Stage 1.5b: Read-Only Cross-Family Pre-Code Physics Critique (guarded against workspace mutations!)
    phys_res, phys_mut, _ = orch._run_guarded_critic(
        "stage15_physics_critic",
        STAGE15_PHYSICS_CRITIQUE_PROMPT.format(instruction=instruction),
        stage_label="stage15_physics",
        images=[],
        budget=2.0,
        home_suffix="_phys",
    )
    phys_obj = (
        {"verdict": "ERROR", "summary": "Stage 1.5 physics critic mutated protected workspace artifacts.", "critical_issues": []}
        if phys_mut
        else _parse_critic_verdict(phys_res, "physics_memo")
    )
    (orch.app_dir / "model" / "physics_critique.json").write_text(
        json.dumps(phys_obj, indent=2), encoding="utf-8"
    )
    raw_memo_p = orch.app_dir / "model" / "physics_memo.md"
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
    (orch.app_dir / "model" / "physics_memo_critiqued.md").write_text(critiqued_memo, encoding="utf-8")

    # Stage 2a-Parallel: Isolated Cross-Family Prototype Exploration (Team A || Team B)
    cons_root = orch.state_dir / "consortium"
    work_a = cons_root / "work_A"
    work_b = cons_root / "work_B"
    prepare_consortium_workspace(orch.app_dir, work_a)
    prepare_consortium_workspace(orch.app_dir, work_b)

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
    cons_tmo = max(300, int(orch.cfg.consortium_timeout_s)) if orch.cfg.consortium_timeout_s else None
    proto_budget = round(6.5 * budget_scale, 2)
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
        f_a = ex.submit(
            orch._call_builder,
            "stage2a_consortium_A",
            prompt_a,
            resume=False,
            budget=proto_budget,
            timeout_s=cons_tmo,
            cwd=work_a,
            cfg_dir_override=orch.state_dir / f"{orch.cfg.builder}_consortium_A",
            session_id="consortium_A",
            track_main_cap=False,
            effort="medium",
        )
        f_b = ex.submit(
            orch._call_peer_builder,
            "stage2a_consortium_B",
            prompt_b,
            cwd=work_b,
            budget=proto_budget,
            timeout_s=cons_tmo,
            session_id="consortium_B",
        )
        for tag_w, fut, sid_w in (("stage2a_consortium_A", f_a, "consortium_A"), ("stage2a_consortium_B", f_b, "consortium_B")):
            try:
                fut.result()
            except Exception as exc:
                print(f"[v3] WARNING: consortium worker {tag_w} raised {type(exc).__name__}: {exc}", flush=True)
                orch._record_stage(
                    tag_w,
                    {"rc": -1, "timed_out": False, "seconds": 0.0, "cost_usd": 0.0, "error": f"{type(exc).__name__}: {exc}"},
                    role="builder",
                    session_id=sid_w,
                    cumulative_session=False,
                )

    # P2-2 Fix: Require usable prototype artifacts (not an empty stub .py) before skipping Charter-B fallback
    b_has_artifacts = _prototype_has_usable_artifacts(work_b)
    consortium_b_fallback_used = False
    if not b_has_artifacts and orch.cfg.enable_consortium_b_fallback:
        print(
            "[v3] consortium Team B emitted no usable prototype artifacts; running isolated fresh-context "
            f"{orch.cfg.builder} Charter B fallback...",
            flush=True,
        )
        consortium_b_fallback_used = True
        orch._call_builder(
            "stage2a_consortium_B_fallback",
            prompt_b
            + "\n\nIMPORTANT: Build Charter B cleanly from scratch as a genuinely distinct mechanistic "
            "alternative to Charter A (isolated workspace; zero shared state with Charter A).",
            resume=False,
            budget=proto_budget,
            timeout_s=cons_tmo,
            cwd=work_b,
            cfg_dir_override=orch.state_dir / f"{orch.cfg.builder}_consortium_B_fallback",
            session_id="consortium_B_fallback",
            track_main_cap=False,
            effort="medium",
        )

    # Deterministic Pre-Holdout Free-Run Bake-Off
    bakeoff = score_consortium_prototypes(work_a, work_b)
    bakeoff_txt = json.dumps(bakeoff, indent=2)
    (orch.app_dir / "model" / "consortium_bakeoff.json").write_text(bakeoff_txt, encoding="utf-8")

    # Archive bake-off diagnostics & images into log_dir/consortium/ (never auth files!)
    arch_dir = orch.log_dir / "consortium"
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

    # Multimodal Cross-Family Mechanism Autopsy (guarded against workspace mutations!)
    autopsy_imgs = [p for p in (bakeoff.get("diagnostic_images") or []) if Path(p).is_file()][:4]
    autopsy_res, _, _ = orch._run_guarded_critic(
        "stage2a_mechanism_autopsy",
        STAGE2A_AUTOPSY_PROMPT.format(
            instruction=instruction,
            bakeoff_json=bakeoff_txt,
            work_a_dir=str(work_a),
            work_b_dir=str(work_b),
        ),
        stage_label="stage2a_mechanism_autopsy",
        images=autopsy_imgs,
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
    (orch.app_dir / "model" / "mechanism_autopsy.md").write_text(autopsy_md + "\n", encoding="utf-8")
    (arch_dir / "mechanism_autopsy.md").write_text(autopsy_md + "\n", encoding="utf-8")
    return work_a, work_b, phys_obj, bakeoff, len(autopsy_md.encode("utf-8")), consortium_b_fallback_used
