"""v6 Phase Driver: SEAL -> BUILD (+watchdog) -> CRITIC/REPAIR -> FREEZE -> UNLOCK -> WRITE-UP -> VERIFY."""
from __future__ import annotations

import argparse
import os
import shutil
import time
from pathlib import Path
from typing import Any

from v6 import __version__
from v6.critic import rerun_original_tests, run_critic_pass
from v6.prompts import (
    build_phase_prompt, critic_repair_prompt, nudge_wrapup_prompt, post_unlock_writeup_prompt, verify_fix_prompt,
)
from v6.vault import (
    VaultError, apply_pre_access_seal, apply_release_boundary, assert_disjoint_dirs, freeze_bundle,
    init_public_retrospective_vault, load_json_dict, unlock_and_score, write_json,
)
from v6.verify import check_offline_replay, verify_workspace
from v6.watchdog import WatchdogResult, run_monitored_claude

ABSTAIN_DECISIONS = frozenset({
    "WITHHOLD", "WITHHELD", "ABSTAIN", "WITHHOLD_ADOPTION_RECOMMENDATION", "DO_NOT_ADOPT",
})


def _claude_cmd(
    prompt: str, *, model: str, claude_bin: str = "claude", session_id: str | None = None,
    has_vault: bool = False, max_budget_usd: float | None = None, bare: bool = False,
) -> list[str]:
    cmd = [
        claude_bin, "-p", prompt, "--model", model,
        "--permission-mode", "bypassPermissions", "--output-format", "stream-json", "--verbose",
    ]
    if bare:
        cmd.append("--bare")
    if session_id:
        cmd.extend(["--resume", session_id])
    if has_vault:
        cmd.extend(["--disallowedTools", "WebFetch,WebSearch"])
    if max_budget_usd is not None and max_budget_usd > 0:
        cmd.extend(["--max-budget-usd", f"{max_budget_usd:.2f}"])
    return cmd


def _build_scientist_env(base_env: dict[str, str] | None = None) -> dict[str, str]:
    env = dict(os.environ if base_env is None else base_env)
    for secret in ("OPENAI_API_KEY", "OPENAI_BASE_URL", "OPENAI_ORG_ID"):
        env.pop(secret, None)
    env.update({"CLAUDE_CODE_DISABLE_BACKGROUND_TASKS": "1", "PYTHONUNBUFFERED": "1"})
    env.setdefault("OMP_NUM_THREADS", "4")
    env.setdefault("OPENBLAS_NUM_THREADS", "4")
    return env


def _detect_scientist_abstention(app_dir: Path) -> bool:
    ans, _ = load_json_dict(app_dir / "output" / "answer.json")
    return bool(ans and str(ans.get("decision") or "").strip().upper() in ABSTAIN_DECISIONS)


def run_study(
    *, instruction_path: Path, workspace_dir: Path, state_dir: Path,
    local_data_dir: Path | None = None, seal_yaml: Path | None = None,
    model: str = "claude-opus-5-6", critic_model: str = "gpt-6.2-sol-healthcare",
    critic_fallback_model: str = "gpt-6.3-astra", claude_bin: str = "claude",
    soft_deadline_s: int = 2700, hard_deadline_s: int = 5400,
    max_budget_usd: float | None = None, repro_timeout_s: int = 120, skip_critic: bool = False,
) -> dict[str, Any]:
    """Execute the complete v6 thin-trust-shell pipeline and always write v6_run_receipt.json."""
    t0 = time.monotonic()
    if (local_data_dir is None) != (seal_yaml is None):
        raise VaultError("local_data_dir and seal_yaml must both be provided or both omitted")
    app_dir, st_dir = workspace_dir.resolve(), state_dir.resolve()
    has_vault = local_data_dir is not None and seal_yaml is not None
    assert_disjoint_dirs(app_dir, st_dir, *([local_data_dir] if local_data_dir is not None else []))
    vault_dir, logs_dir, critic_dir = st_dir / "vault", st_dir / "logs", st_dir / "critic_tests"
    data_dir_rel = "local_data" if has_vault else "data_collected"

    receipt: dict[str, Any] = {
        "v6_version": __version__, "model": model, "status": "running",
        "seal_mode": "pre_access" if has_vault else "public_retrospective",
        "seal_isolation": "same_uid_directory_separation" if has_vault else "none",
        "verdict": None, "reasons": [], "holdout_looks": 0, "metrics": {}, "trial_results": [],
        "critic": {"skipped": skip_critic}, "pre_repro": {}, "verify": {"ok": False, "failed": []},
        "n_frozen_files": 0, "total_cost_usd": 0.0, "cost_unknown_phases": [], "phases": [],
    }
    total_cost, unsaved = 0.0, 0.0
    try:
        for d in (app_dir, app_dir / "model", app_dir / "policy", app_dir / "output", vault_dir, logs_dir):
            d.mkdir(parents=True, exist_ok=True)
        instruction = instruction_path.resolve().read_text(encoding="utf-8")
        if has_vault and local_data_dir is not None and seal_yaml is not None:
            vault_state = apply_pre_access_seal(
                local_data_dir, seal_yaml, app_dir / "local_data", vault_dir, workspace_dir=app_dir,
            )
        else:
            (app_dir / "data_collected").mkdir(parents=True, exist_ok=True)
            vault_state = init_public_retrospective_vault(vault_dir, workspace_dir=app_dir)
        receipt.update({"seal_mode": vault_state["seal_mode"], "seal_isolation": vault_state["seal_isolation"]})
        env = _build_scientist_env()
        use_bare = has_vault and bool(env.get("ANTHROPIC_API_KEY", "").strip())

        def _budget_ok() -> bool:
            return max_budget_usd is None or total_cost < max_budget_usd

        def _run_turn(
            name: str, prompt: str, soft_s: int, hard_s: int, sid: str | None, *, graces: int = 0, share: float = 1.0,
        ) -> WatchdogResult:
            nonlocal total_cost, unsaved
            turn_cap = None if max_budget_usd is None else round(max(0.01, max_budget_usd * share - total_cost), 2)
            res = run_monitored_claude(
                _claude_cmd(
                    prompt, model=model, claude_bin=claude_bin, session_id=sid,
                    has_vault=has_vault, max_budget_usd=turn_cap, bare=use_bare,
                ),
                cwd=app_dir, env=env, stream_path=logs_dir / f"{name}_stream.jsonl",
                soft_deadline_s=soft_s, hard_deadline_s=hard_s, max_graces=graces,
            )
            if isinstance(res.cost_usd, (int, float)):
                total_cost = max(total_cost, unsaved + float(res.cost_usd)) if sid else (total_cost + float(res.cost_usd))
            else:
                receipt["cost_unknown_phases"].append(name)
                if turn_cap is not None:
                    total_cost = unsaved = max_budget_usd if sid else turn_cap
            receipt["phases"].append({
                "phase": name, "rc": res.rc, "elapsed_s": res.elapsed_s, "cost_usd": res.cost_usd,
                "timed_out": res.timed_out, "hard_stopped": res.hard_stopped,
                "graces_used": res.graces_used, "last_state": res.last_state,
            })
            return res

        # 1. BUILD (+LLM progress watchdog grace; 70% cap share reserves room for wrapup/repair/writeup)
        build_prompt = build_phase_prompt(
            instruction, soft_minutes=max(1, soft_deadline_s // 60),
            hard_minutes=max(2, hard_deadline_s // 60), has_vault=has_vault,
        )
        build_res = _run_turn("01_build", build_prompt, soft_deadline_s, hard_deadline_s, None, graces=2, share=0.70)
        session_id = build_res.session_id
        if session_id and _budget_ok() and not build_res.hard_stopped and (build_res.timed_out or build_res.rc != 0):
            nudge = build_res.nudge_message or f"Previous turn exited rc={build_res.rc}; finalize complete outputs."
            _run_turn("01b_wrapup", nudge_wrapup_prompt(nudge), 600, 720, session_id)

        # 2. PRE-FREEZE CRITIC (+ conditional 2nd equation-audit pass if Pass 1 saturates 5/5)
        if not skip_critic:
            cpass = run_critic_pass(
                instruction, app_dir, critic_dir, data_dir_rel=data_dir_rel,
                model=critic_model, fallback_model=critic_fallback_model,
            )
            accepted = cpass["accepted"]
            receipt["critic"] = {
                "meta": cpass["meta"], "n_accepted": len(accepted),
                "n_dropped": len(cpass["dropped"]), "dropped": cpass["dropped"],
            }
            if accepted and session_id and _budget_ok():
                _run_turn("02_critic_repair", critic_repair_prompt(accepted), 900, 1200, session_id)
                receipt["critic"]["post_repair"] = rerun_original_tests(accepted, app_dir, critic_dir, data_dir_rel=data_dir_rel)
                if len(accepted) >= 5 and _budget_ok():
                    cpass2 = run_critic_pass(
                        instruction, app_dir, critic_dir / "pass2", data_dir_rel=data_dir_rel,
                        model=critic_model, fallback_model=critic_fallback_model, focus="equations",
                    )
                    acc2 = cpass2["accepted"]
                    receipt["critic"]["pass2"] = {"meta": cpass2["meta"], "n_accepted": len(acc2), "n_dropped": len(cpass2["dropped"])}
                    if acc2 and _budget_ok():
                        _run_turn("02c_critic_repair_2", critic_repair_prompt(acc2), 720, 960, session_id)
                        receipt["critic"]["pass2"]["post_repair"] = rerun_original_tests(
                            accepted + acc2, app_dir, critic_dir, data_dir_rel=data_dir_rel,
                        )

        # 3. PRE-FREEZE REPRO SMOKE (mandatory before freeze/unlock; preserves holdout look if broken)
        pre_repro = check_offline_replay(app_dir, data_dir_rel=data_dir_rel, timeout_s=repro_timeout_s)
        if not pre_repro.get("passed") and session_id and _budget_ok():
            _run_turn("02b_repro_fix", verify_fix_prompt({"offline_replay": pre_repro}, frozen_model=False), 600, 720, session_id)
            pre_repro = check_offline_replay(app_dir, data_dir_rel=data_dir_rel, timeout_s=repro_timeout_s)
        receipt["pre_repro"] = pre_repro

        # 4. PRECONDITIONS -> FREEZE -> 5. ATOMIC SINGLE-LOOK UNLOCK & RELEASE BOUNDARY
        if not any((app_dir / "model").rglob("*.py")):
            receipt["status"] = "failed_pre_unlock:empty_model"
            return receipt
        if not pre_repro.get("passed"):
            receipt["status"] = "failed_pre_unlock:offline_replay_failed"
            return receipt
        if has_vault and not (app_dir / "output" / "forecast.csv").is_file():
            receipt["status"] = "failed_pre_unlock:missing_forecast_csv"
            return receipt

        freeze_receipt = freeze_bundle(app_dir, vault_dir)
        receipt["n_frozen_files"] = len(freeze_receipt["hashes"])
        audit = unlock_and_score(app_dir, vault_dir, scientist_abstained=_detect_scientist_abstention(app_dir))
        apply_release_boundary(app_dir, audit, vault_dir=vault_dir, quarantine_pre_unlock_prose=True)
        receipt.update({k: audit[k] for k in ("verdict", "reasons", "holdout_looks", "metrics", "trial_results")})

        def _escalate_if_abstained() -> None:
            nonlocal audit
            if audit["verdict"] == "RELEASED" and _detect_scientist_abstention(app_dir):
                audit = {**audit, "verdict": "WITHHELD", "reasons": list(audit["reasons"]) + ["post_unlock_scientist_withheld"]}
                write_json(vault_dir / "host_audit.json", audit)
                receipt.update({"verdict": audit["verdict"], "reasons": audit["reasons"]})

        # 6. POST-UNLOCK WRITE-UP (zero model edits allowed; one-way RELEASED -> WITHHELD escalation honored)
        if session_id and _budget_ok():
            _run_turn("03_writeup", post_unlock_writeup_prompt(audit), 600, 780, session_id)
            _escalate_if_abstained()
            apply_release_boundary(app_dir, audit, vault_dir=vault_dir)

        # 7. VERIFY (6 structural checks against host-private vault + at most 1 output-only fix turn)
        vkw = {"vault_dir": vault_dir, "data_dir_rel": data_dir_rel, "require_bibliography": not has_vault}
        vrep = verify_workspace(app_dir, expected_audit=audit, repro_timeout_s=repro_timeout_s, **vkw)
        if not vrep["ok"] and session_id and _budget_ok():
            fail_map = {k: vrep["checks"][k] for k in vrep["failed"]}
            _run_turn("04_verify_fix", verify_fix_prompt(fail_map, frozen_model=True), 420, 600, session_id)
            _escalate_if_abstained()
            apply_release_boundary(app_dir, audit, vault_dir=vault_dir)
            vrep = verify_workspace(app_dir, expected_audit=audit, repro_timeout_s=repro_timeout_s, **vkw)
        if not vrep["ok"] and (out_sc := app_dir / "output" / "scenarios.csv").is_file():
            expl = app_dir / "output" / "exploratory"
            expl.mkdir(parents=True, exist_ok=True)
            shutil.move(str(out_sc), str(expl / "unverified_scenarios.csv"))
        receipt["verify"] = vrep
        receipt["status"] = "completed" if vrep["ok"] else "verification_failed"
        return receipt
    except Exception as exc:
        receipt["status"], receipt["error"] = f"error:{type(exc).__name__}", str(exc)
        raise
    finally:
        receipt["total_cost_usd"], receipt["elapsed_s"] = round(total_cost, 4), round(time.monotonic() - t0, 2)
        write_json(st_dir / "v6_run_receipt.json", receipt)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="modeling-agentic v6 thin trust shell runner")
    for flg, kw in (
        ("--instruction", {"required": True, "type": Path, "dest": "instruction_path"}),
        ("--workspace", {"required": True, "type": Path, "dest": "workspace_dir"}),
        ("--state-dir", {"required": True, "type": Path, "dest": "state_dir"}),
        ("--local-data-dir", {"type": Path, "default": None}),
        ("--seal-yaml", {"type": Path, "default": None}),
        ("--model", {"default": "claude-opus-5-6"}),
        ("--critic-model", {"default": "gpt-6.2-sol-healthcare"}),
        ("--critic-fallback-model", {"default": "gpt-6.3-astra"}),
        ("--claude-bin", {"default": shutil.which("claude") or "claude"}),
        ("--soft-deadline-s", {"type": int, "default": 2700}),
        ("--hard-deadline-s", {"type": int, "default": 5400}),
        ("--max-budget-usd", {"type": float, "default": None}),
        ("--repro-timeout-s", {"type": int, "default": 120}),
        ("--skip-critic", {"action": "store_true"}),
    ):
        ap.add_argument(flg, **kw)
    rec = run_study(**vars(ap.parse_args(argv)))
    st, vd, ok = rec["status"], rec["verdict"], rec["verify"]["ok"]
    print(f"[v6] DONE status={st} verdict={vd} verify_ok={ok} cost=${rec['total_cost_usd']:.2f} elapsed={rec['elapsed_s']}s", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
