#!/usr/bin/env python3
"""Deterministic exit verifier for modeling-agentic v3/v4.

Disease-agnostic hard verification gate executed before Stage 2b lock, handoff, and post-sync:
  1. Contract & primary data integrity (decision_contract.yaml + data_collected/manifest.json + SHA-256)
  2. Deliverables & strict model_spec.yaml 8-slot key + field-type + JSON-safety validation
  3. Clean-room offline reproducibility (.py + verified data_collected/ only, socket-blocked) + v3_coupling_probe
  4. Numerical invariants, TAIL_EXPLOSION, CEA dominance consistency & scalar/auxiliary parity
  5. Calibration, pre-lock sanity gates (TAIL_EXPLOSION, SOLVER_NON_CONSERVATION, NEGATIVE_TRAIN_R2),
     production vs synthetic-recovery/rolling-fold ESS, R-hat, step-halving & holdout audit
  6. Traceability (answer.json <-> report.md >=90%), claim provenance, and clean publication_brief.md preamble

NOTE (Anti-Amnesia Policy): Before adding or re-hardening any regex/AST heuristic gate here,
read `docs/VERIFIER_RULE_PRUNING_LOG.md` (records every rule retired/demoted in v4.6.0-v4.7.0,
its original bug, why it was pruned, what replaces it, and empirical re-introduction criteria).
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any, Sequence

from v3._verifier.calibration import check_calibration_and_holdout, check_calibration_stage_deliverables
from v3._verifier.common import (
    ANSWER_METADATA_KEYS, BURDEN_COUNT_TOKENS, CAVEAT_PUBLISHABLE_CODES, DOI_RE,
    EXPLICIT_SIGNED_TOKENS, HOLDOUT_SPLIT_ALIASES, HOLDOUT_SPLIT_TOKENS, PMID_RE,
    SIGNED_METRIC_TOKENS, STRUCTURAL_REPAIR_CODES, _CLAIM_EVIDENCE_FIELDS, _DET_SENS_TOKENS,
    _ESS_KEYS, _FIXED_INPUT_METRIC_TOKENS, _FORBIDDEN_CACHE_EXTS, _LABEL_REF_RE,
    _PMCID_RE, _PROB_SENS_TOKENS, _RHAT_KEYS, _SCEN_VALUE_COLS, _SYNTH_ESS_KEYS,
    _VALID_CLAIM_TYPES,
    _collect_fork_invariance, _collect_verified_manifest_files, _detect_workspace_v352, _is_ambiguous_burden_metric,
    _is_signed_metric, _load_csv_rows, _load_manifest_entries, _matches_seal_quarantine,
    _metric_tokens, _normalize_rel_data_path, _read_holdout_audit_state, _safe_read_json, _sha256, _to_float,
    _validate_json_safe_tree, classify_hard_failure_code,
)
from v3._verifier.contract import (
    _bib_ref_resolves, _build_bib_index, _evidence_contract_issues,
    _extract_contract_claim_types, _load_yaml_strict_unique, _normalize_pivotal_contract_spec,
    _pivotal_targets_contract_issues, check_bibliography_cutoff, check_claim_provenance,
    check_data_and_contract, check_intervention_contract, check_pivotal_targets,
    extract_evidence_cutoff_year, validate_intervention_contract_doc,
)
from v3._verifier.policy import (
    _collect_answer_scalars, _extract_report_numbers, _num_in_report,
    audit_lever_flow_map, check_brief_clean_preamble, check_brief_preamble_text,
    check_cea_dominance_consistency, check_cross_file_parity, check_deliverables,
    check_invariants_and_policy, check_lever_flow_audit, check_publication_brief_honesty,
    check_report_audit, check_sensitivity_audit,
)
from v3._verifier.repro import (
    _collect_prob_draw_counts,
    check_cross_os_portability,
    check_offline_reproduction,
    check_post_freeze_boltons,
    check_pre_unlock_frozen_probe,
)

__all__ = [
    "ANSWER_METADATA_KEYS", "BURDEN_COUNT_TOKENS", "CAVEAT_PUBLISHABLE_CODES", "DOI_RE",
    "EXPLICIT_SIGNED_TOKENS", "HOLDOUT_SPLIT_ALIASES", "HOLDOUT_SPLIT_TOKENS", "PMID_RE",
    "SIGNED_METRIC_TOKENS", "STRUCTURAL_REPAIR_CODES", "audit_lever_flow_map", "classify_hard_failure_code",
    "check_brief_clean_preamble", "check_brief_preamble_text", "check_calibration_and_holdout",
    "check_calibration_stage_deliverables", "check_cea_dominance_consistency",
    "check_bibliography_cutoff", "check_claim_provenance", "check_cross_file_parity", "check_cross_os_portability", "check_data_and_contract",
    "check_deliverables", "check_intervention_contract", "check_invariants_and_policy", "check_lever_flow_audit",
    "check_offline_reproduction", "check_post_freeze_boltons",
    "check_pre_unlock_frozen_probe",
    "check_pivotal_targets", "check_publication_brief_honesty", "check_report_audit",
    "check_sensitivity_audit", "extract_evidence_cutoff_year", "validate_intervention_contract_doc",
    "verify_workspace", "main",
]


def verify_workspace(
    app_dir: str | Path,
    *,
    stage: str = "full",
    run_repro: bool = True,
    repro_timeout_s: int = 300,
    extra_pythonpath: str | None = None,
    write_report: bool = True,
    sealed_preholdout: bool = False,
    forbidden_roots: Sequence[str | Path] | None = None,
    locked_contract_path: str | Path | None = None,
    locked_intervention_contract_path: str | Path | None = None,
    locked_intervention_contract_absent: bool = False,
    is_deep: bool = False,
    evidence_cutoff_year: int | None = None,
    repro_cache_dir: str | Path | None = None,
    host_seal_audit: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run deterministic verification gate on `app_dir` and return structured report dict."""
    root = Path(app_dir).resolve()
    hard: list[str] = []
    warn: list[str] = []
    metrics: dict[str, Any] = {}

    check_data_and_contract(root, hard, warn, metrics, sealed_preholdout=sealed_preholdout)
    check_intervention_contract(
        root, hard, warn, metrics,
        locked_intervention_contract_path=locked_intervention_contract_path,
        locked_intervention_contract_absent=locked_intervention_contract_absent,
    )
    if stage == "cal":
        check_calibration_stage_deliverables(root, hard, warn, metrics)
        check_calibration_and_holdout(
            root, hard, warn, metrics, sealed_preholdout=sealed_preholdout, stage="cal", is_deep=is_deep,
            locked_contract_path=locked_contract_path,
        )
        check_pivotal_targets(root, hard, warn, metrics, stage="cal", locked_contract_path=locked_contract_path)
        check_pre_unlock_frozen_probe(
            root, hard, warn, metrics,
            locked_contract_path=locked_contract_path,
            locked_intervention_contract_path=locked_intervention_contract_path,
            extra_pythonpath=extra_pythonpath, forbidden_roots=forbidden_roots,
        )
        out_p = root / "v3_verify_cal_report.json"
    else:
        check_deliverables(root, hard, warn, metrics)
        check_invariants_and_policy(root, hard, warn, metrics)
        check_post_freeze_boltons(
            root, hard, warn, metrics,
            host_seal_audit=host_seal_audit, locked_contract_path=locked_contract_path,
        )
        check_cea_dominance_consistency(root, hard, warn, metrics)
        check_sensitivity_audit(root, hard, warn, metrics, locked_contract_path=locked_contract_path)
        if run_repro and (root / "model" / "reproduce.py").is_file() and (root / "output" / "scenarios.csv").is_file():
            check_offline_reproduction(
                root, hard, warn, metrics,
                timeout_s=repro_timeout_s, extra_pythonpath=extra_pythonpath, forbidden_roots=forbidden_roots,
                locked_contract_path=locked_contract_path, repro_cache_dir=repro_cache_dir,
                host_seal_audit=host_seal_audit,
            )
        check_lever_flow_audit(
            root, hard, warn, metrics,
            locked_contract_path=locked_contract_path,
            locked_intervention_contract_path=locked_intervention_contract_path,
        )
        check_calibration_and_holdout(
            root, hard, warn, metrics, sealed_preholdout=sealed_preholdout, stage="full", is_deep=is_deep,
            locked_contract_path=locked_contract_path,
        )
        check_pivotal_targets(root, hard, warn, metrics, stage="full", locked_contract_path=locked_contract_path)
        check_claim_provenance(root, hard, warn, metrics, locked_contract_path=locked_contract_path)
        check_cross_file_parity(root, hard, warn, metrics)
        check_report_audit(root, hard, warn, metrics, locked_contract_path=locked_contract_path)
        check_bibliography_cutoff(root, hard, metrics, evidence_cutoff_year=evidence_cutoff_year)
        check_brief_clean_preamble(root, warn, metrics)
        out_p = root / "v3_verify_report.json"

    for fn in (("calibration.json",) if stage == "cal" else ("calibration.json", "sensitivity.json")):
        if isinstance(fdoc := _safe_read_json(root / "output" / fn), dict):
            _collect_fork_invariance(fdoc, metrics)

    report = {
        "stage": stage,
        "ok": len(hard) == 0,
        "hard_failures": hard,
        "hard_codes": [classify_hard_failure_code(m) for m in hard],
        "warnings": warn,
        "metrics": metrics,
    }
    if write_report:
        if root.is_symlink() or out_p.is_symlink():
            raise ValueError(f"Refusing to write verifier report through symlink: {out_p}")
        out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> int:
    ap = argparse.ArgumentParser(description="modeling-agentic deterministic exit verifier")
    ap.add_argument("--app-dir", default=os.environ.get("V3_APP_DIR", "/app"))
    ap.add_argument("--stage", choices=["cal", "full"], default="full")
    ap.add_argument("--skip-repro", action="store_true")
    ap.add_argument("--repro-timeout", type=int, default=int(os.environ.get("V3_REPRO_TIMEOUT_S", "300")))
    ap.add_argument("--locked-intervention-contract", default=None, help="Optional host-locked intervention_contract.yaml path for immutability check")
    args = ap.parse_args()
    rep = verify_workspace(
        args.app_dir, stage=args.stage, run_repro=not args.skip_repro, repro_timeout_s=args.repro_timeout,
        locked_intervention_contract_path=args.locked_intervention_contract,
    )
    print(json.dumps(rep, indent=2), flush=True)
    return 0 if rep["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
