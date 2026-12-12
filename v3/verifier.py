#!/usr/bin/env python3
"""Deterministic exit verifier for modeling-agentic v3.

Disease-agnostic hard verification gate executed before handoff (and after Stage 4b sync):
  1. Contract & primary data integrity (decision_contract.yaml + data_collected/manifest.json + URLs + SHA-256)
  2. Deliverable completeness & strict model_spec.yaml 8-slot key + field-type validation
  3. Clean-room offline reproducibility (copies ONLY .py source files + data_collected/ into an isolated
     temp dir with proxy-blocked network — physically preventing silent cached-posterior reloads!)
  4. Numerical invariants & policy-surface integrity (no NaN/Inf, non-negative burden/count metrics across
     point/ci_low/ci_high, strict ci_low <= point <= ci_high, no [0,0] binary CIs, no collapsed arms)
  5. Calibration, visual-metric fidelity & per-stream holdout/trend/ESS/identifiability gate
  6. Recursive answer.json <-> report.md headline scalar traceability (>=90%), cross-file posterior parity
     (calibration.json <-> model_spec.yaml), claim provenance, and bibliography citation integrity

Implementation is modularized under `v3/_verifier/` (`common`, `contract`, `repro`, `calibration`, `policy`);
this module re-exports all public and internal symbols for full backwards compatibility.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any, Sequence

from v3._verifier.calibration import (
    check_calibration_and_holdout,
    check_calibration_stage_deliverables,
)
from v3._verifier.common import (
    ANSWER_METADATA_KEYS,
    BURDEN_COUNT_TOKENS,
    CAVEAT_PUBLISHABLE_CODES,
    DOI_RE,
    EXPLICIT_SIGNED_TOKENS,
    HOLDOUT_SPLIT_ALIASES,
    HOLDOUT_SPLIT_TOKENS,
    PMID_RE,
    SIGNED_METRIC_TOKENS,
    STRUCTURAL_REPAIR_CODES,
    _CLAIM_EVIDENCE_FIELDS,
    _DET_SENS_TOKENS,
    _ESS_KEYS,
    _FIXED_INPUT_METRIC_TOKENS,
    _FORBIDDEN_CACHE_EXTS,
    _HO_CTX_PAT,
    _LABEL_REF_RE,
    _ONCE_VERB_PAT,
    _PMCID_RE,
    _PROB_SENS_TOKENS,
    _RHAT_KEYS,
    _SCEN_VALUE_COLS,
    _UNTOUCHED_HOLDOUT_RE,
    _VALID_CLAIM_TYPES,
    _collect_prob_draw_counts,
    _collect_verified_manifest_files,
    _detect_workspace_v352,
    _is_ambiguous_burden_metric,
    _is_signed_metric,
    _load_csv_rows,
    _load_manifest_entries,
    _matches_seal_quarantine,
    _metric_tokens,
    _normalize_rel_data_path,
    _read_holdout_audit_state,
    _sha256,
    _to_float,
    _validate_json_safe_tree,
    classify_hard_failure_code,
)
from v3._verifier.contract import (
    _bib_ref_resolves,
    _build_bib_index,
    _evidence_contract_issues,
    _extract_contract_claim_types,
    _normalize_pivotal_contract_spec,
    _pivotal_targets_contract_issues,
    check_claim_provenance,
    check_data_and_contract,
    check_pivotal_targets,
)
from v3._verifier.policy import (
    _collect_answer_scalars,
    _extract_report_numbers,
    _num_in_report,
    check_cea_dominance_consistency,
    check_cross_file_parity,
    check_deliverables,
    check_invariants_and_policy,
    check_publication_brief_honesty,
    check_report_audit,
    check_sensitivity_audit,
)
from v3._verifier.repro import check_offline_reproduction

def verify_workspace(
    app_dir: str | Path,
    *,
    stage: str = "full",
    run_repro: bool = True,
    repro_timeout_s: int = 420,
    extra_pythonpath: str | None = None,
    write_report: bool = True,
    sealed_preholdout: bool = False,
    forbidden_roots: Sequence[str | Path] | None = None,
    locked_contract_path: str | Path | None = None,
    is_deep: bool = False,
) -> dict[str, Any]:
    """Run deterministic v3 verification gate on `app_dir` and return structured report dict."""
    root = Path(app_dir).resolve()
    hard: list[str] = []
    warn: list[str] = []
    metrics: dict[str, Any] = {}

    check_data_and_contract(root, hard, warn, metrics, sealed_preholdout=sealed_preholdout)
    if stage == "cal":
        check_calibration_stage_deliverables(root, hard, warn, metrics)
        check_calibration_and_holdout(
            root, hard, warn, metrics, sealed_preholdout=sealed_preholdout, stage="cal", is_deep=is_deep,
        )
        check_pivotal_targets(root, hard, warn, metrics, stage="cal", locked_contract_path=locked_contract_path)
        out_p = root / "v3_verify_cal_report.json"
    else:
        check_deliverables(root, hard, warn, metrics)
        check_invariants_and_policy(root, hard, warn, metrics)
        check_cea_dominance_consistency(root, hard, warn, metrics)
        check_sensitivity_audit(root, hard, warn, metrics)
        if run_repro and (root / "model" / "reproduce.py").is_file() and (root / "output" / "scenarios.csv").is_file():
            check_offline_reproduction(
                root,
                hard,
                warn,
                metrics,
                timeout_s=repro_timeout_s,
                extra_pythonpath=extra_pythonpath,
                forbidden_roots=forbidden_roots,
            )
        check_calibration_and_holdout(
            root, hard, warn, metrics, sealed_preholdout=sealed_preholdout, stage="full", is_deep=is_deep,
        )
        check_pivotal_targets(root, hard, warn, metrics, stage="full", locked_contract_path=locked_contract_path)
        check_claim_provenance(root, hard, warn, metrics, locked_contract_path=locked_contract_path)
        check_cross_file_parity(root, hard, warn, metrics)
        check_report_audit(root, hard, warn, metrics)
        out_p = root / "v3_verify_report.json"

    hard_codes = [classify_hard_failure_code(m) for m in hard]
    report = {
        "stage": stage,
        "ok": len(hard) == 0,
        "hard_failures": hard,
        "hard_codes": hard_codes,
        "warnings": warn,
        "metrics": metrics,
    }
    if write_report:
        out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> int:
    ap = argparse.ArgumentParser(description="modeling-agentic v3 deterministic exit verifier")
    ap.add_argument("--app-dir", default=os.environ.get("V3_APP_DIR", "/app"))
    ap.add_argument("--stage", choices=["cal", "full"], default="full")
    ap.add_argument("--skip-repro", action="store_true")
    ap.add_argument("--repro-timeout", type=int, default=int(os.environ.get("V3_REPRO_TIMEOUT_S", "420")))
    args = ap.parse_args()

    rep = verify_workspace(
        args.app_dir,
        stage=args.stage,
        run_repro=not args.skip_repro,
        repro_timeout_s=args.repro_timeout,
    )
    print(json.dumps(rep, indent=2), flush=True)
    return 0 if rep["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
