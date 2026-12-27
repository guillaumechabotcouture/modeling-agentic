"""Concise, domain-free phase prompts for the v6 native scientist workflow."""
from __future__ import annotations

import json
from typing import Any


def build_phase_prompt(
    instruction: str, *, soft_minutes: int, hard_minutes: int, has_vault: bool, vault_index_rel: str | None = None,
) -> str:
    """Wrap the verbatim task instruction with minimal, non-intrusive custody & replay rules."""
    if has_vault:
        vault_note = (
            f"\n- **Physical Pre-Access Seal:** Holdout/trial outcomes are physically sealed outside your workspace. "
            f"Inspect `{vault_index_rel}` for exact `(file, row, column, role)` targets and write pre-unlock "
            "predictions for every listed `(file, row, column)` to `output/forecast.csv` with exact columns "
            "`target,role,file,row,column,point,lo95,hi95` before finishing this phase. Do NOT guess or fabricate "
            "held-out values; predict strictly from visible data."
        )
    else:
        vault_note = (
            "\n- **Open-Web Retrospective Split:** Archive raw retrieved datasets under `data_collected/` with "
            "`manifest.json`, and write `output/calibration_fit.csv` with columns "
            "`period,stratum,metric,observed,modeled,ci_low,ci_high,split` (marking train vs `holdout`/`val` rows "
            "honestly without claiming pre-access blinding)."
        )
    return (
        f"{instruction.strip()}\n\n"
        "---\n"
        "## Operational Custody & Reproducibility Contract\n"
        f"- **Time Budget:** Soft target **{soft_minutes} min** (hard cap **{hard_minutes} min**). Write complete "
        "(non-quick) deliverables well before the soft limit.\n"
        "- **Native Ownership:** Write clean scientific code under `model/` and native outputs under `output/` "
        "(`model_spec.yaml`, `bibliography.json`, `calibration.json`, `calibration_fit.csv`, `sensitivity.json`, "
        "`answer.json`, `report.md`). Stage candidate policy table at `policy/scenarios.csv` with columns "
        "`scenario,metric,perspective,point,ci_low,ci_high` (the host promotes or quarantines it at release)."
        f"{vault_note}\n"
        "- **Fast Offline Replay (`<120s`):** `model/reproduce.py` must run offline reading `DMB_DATA_DIR` and "
        "writing to `DMB_OUT_DIR` in <120s (save fitted draws under `model/` so replay recomputes outputs without "
        "re-running long MCMC/SMC chains).\n"
        "- **Clean Machine-Readable Outputs:** Strictly valid JSON (`allow_nan=False`, never `NaN`/`Infinity`); "
        "use exact scenario, metric, and parameter names and base units stated in the task instruction across "
        "`scenarios.csv`, `calibration.json` (with explicit top-level fitted summary values), `model_spec.yaml`, and "
        "`answer.json[\"scalar_outputs\"]` (flat finite top-level headline numbers; do not rename keys or rescale "
        "counts to thousands); format `calibration.json[\"identifiability\"]` (if present) as a JSON object/dict; "
        "reference bibliography IDs/DOIs directly in `report.md` (e.g. `[@id]` or DOI).\n"
    )


def nudge_wrapup_prompt(nudge_message: str) -> str:
    return (
        f"Progress watchdog notice: {nudge_message}\n"
        "Finalize your current fix, ensure `model/reproduce.py` runs offline in <120s, and write complete "
        "(non-quick) `policy/scenarios.csv`, `output/forecast.csv` (if sealed), `output/calibration.json`, "
        "`output/calibration_fit.csv`, and `output/answer.json` now."
    )


def critic_repair_prompt(failing_tests: list[dict[str, Any]]) -> str:
    blocks = [
        f"### Test `{t['id']}` (affects: `{t['affects']}`)\n- **Why:** {t['why']}\n"
        f"- **Test file:** `{t['workspace_rel']}`\n- **Failure output:**\n```\n{t['failure_tail']}\n```"
        for t in failing_tests
    ]
    return (
        "An independent scientific critic produced these **verified failing Python assertion tests** "
        "(each ran offline in an isolated copy and failed with `AssertionError`):\n\n"
        + "\n\n".join(blocks)
        + "\n\nFor each test: fix the bug in `model/` and rerun your outputs so the test passes, OR write a concise "
        "evidence-backed rebuttal in `output/critic_rebuttals.json` (`{\"<test_id>\": \"...\"}`). "
        "The host re-runs the original immutable test bytes against a clean copy."
    )


def post_unlock_writeup_prompt(audit: dict[str, Any]) -> str:
    verdict = str(audit.get("verdict") or "WITHHELD").upper()
    brief_audit = {k: v for k, v in audit.items() if k != "frozen_hashes"}
    summary_json = json.dumps(brief_audit, indent=2)
    if verdict == "WITHHELD":
        return (
            "The host unlocked the sealed holdout/trial ONCE (`holdout_looks = 1`) and issued **`WITHHELD`**.\n"
            f"```json\n{summary_json}\n```\n"
            "**Mandatory Rules (Do NOT edit `model/`, `policy/`, or `output/forecast.csv`):**\n"
            "1. Issue NO positive adoption recommendation and NO headline cost-effectiveness/ICER table.\n"
            "2. Report exact unlocked holdout/trial diagnostics, separate prior/parameter misspecification from "
            "structural falsification in `output/sensitivity.json` and `output/report.md`, report model-free "
            "observed/unit-cost/budget facts, quarantine exploratory numbers strictly in an Appendix and "
            "`output/exploratory/`, and prioritize empirical field/surveillance (EVSI) next steps.\n"
            "3. Write final `output/report.md`, `output/publication_brief.md`, `output/answer.json` "
            "(`decision = \"WITHHOLD_ADOPTION_RECOMMENDATION\"`, `headline_icer = null`, `holdout_looks = 1`), "
            "and `output/sensitivity.json`."
        )
    return (
        "The host completed one-shot holdout scoring (`holdout_looks = 1`) and issued **`RELEASED`**.\n"
        f"```json\n{summary_json}\n```\n"
        "**Do NOT edit frozen `model/`, `policy/`, or `output/forecast.csv`.** Write final `output/report.md`, "
        "`output/publication_brief.md`, `output/answer.json` (with flat finite top-level `scalar_outputs`), "
        "and `output/sensitivity.json` citing bibliography IDs/DOIs. Keep `report.md` strictly reconciled with "
        "frozen `model/` outputs; if you discover a material post-freeze bug in `model/`, do NOT ship an "
        "unreconciled patch — set `answer.json[\"decision\"] = \"WITHHOLD_ADOPTION_RECOMMENDATION\"` and document it."
    )


def verify_fix_prompt(failed_checks: dict[str, Any], *, frozen_model: bool) -> str:
    scope = (
        "Edit ONLY files under `output/` (do NOT edit frozen `model/`, `policy/`, or `output/forecast.csv`)."
        if frozen_model
        else "Fix `model/reproduce.py` (must complete offline in <120s) and/or `output/` formatting."
    )
    return (
        "Pre-publication structural verification failed:\n"
        f"```json\n{json.dumps(failed_checks, indent=2)}\n```\n"
        f"{scope} Emit strictly valid JSON (`allow_nan=False`)."
    )
