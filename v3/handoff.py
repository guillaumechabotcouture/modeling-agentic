"""Persist the modeling result and retry downstream work independently."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from typing import Any

from v3.holdout_seal import hash_tree_recursive
from v3.publish import convert_md_to_docx

ARTIFACT_DIRS = ("model", "output", "data_collected")
HANDOFF = "v3_handoff.json"


def artifact_hashes(root: Path, *, include_brief: bool = True) -> dict[str, str]:
    files: dict[str, str] = {}
    for c_name in ("decision_contract.yaml", "intervention_contract.yaml"):
        contract = root / c_name
        if contract.is_file() and not contract.is_symlink():
            files[contract.name] = hashlib.sha256(contract.read_bytes()).hexdigest()
    for name in ARTIFACT_DIRS:
        for path, digest in hash_tree_recursive(root / name, exclude_names=frozenset()).items():
            if name == "output" and Path(path).name in ("publication_brief.docx", "calibration_dashboard.html"):
                continue
            if name == "output" and not include_brief and Path(path).name in ("publication_brief.md", "governance_appendix.md"):
                continue
            files[f"{name}/{path}"] = digest
    return files


def write_handoff(
    root: Path,
    *,
    verification: dict[str, Any],
    publication: str,
    claim_review: dict[str, Any] | None = None,
) -> None:
    if not verification.get("ok"):
        modeling_status = "verification_failed"
    elif isinstance(claim_review, dict) and (
        str(claim_review.get("study_admission") or "").strip().lower()
        in ("block", "blocked", "blocked_calibration", "calibration_blocked")
        or claim_review.get("should_hard_block") is True
        or (
            str(claim_review.get("recheck_verdict") or claim_review.get("verdict") or "").strip().upper() == "REVISE"
            and bool(claim_review.get("open_pivotal_fixable"))
        )
    ):
        modeling_status = "blocked_by_critic"
    elif str(publication or "").strip().lower() == "blocked_calibration":
        modeling_status = "blocked_by_critic" if isinstance(claim_review, dict) else "blocked_calibration"
    else:
        modeling_status = "verified"
    record: dict[str, Any] = {
        "schema": 1,
        "modeling": modeling_status,
        "publication": publication,
        "benchmark_grade": "external",
        "files": artifact_hashes(root, include_brief=publication != "pending"),
    }
    if isinstance(claim_review, dict):
        if claim_review.get("study_admission") is not None:
            record["study_admission"] = str(claim_review.get("study_admission"))
        open_piv = claim_review.get("open_pivotal_fixable")
        if isinstance(open_piv, list):
            record["open_high_pivotal_findings"] = len(open_piv)
    with tempfile.NamedTemporaryFile("w", dir=root, prefix=".v3_handoff_", delete=False, encoding="utf-8") as tmp:
        staging = Path(tmp.name)
        json.dump(record, tmp, indent=2)
    try:
        staging.replace(root / HANDOFF)
    finally:
        staging.unlink(missing_ok=True)


def _validated_handoff(root: Path) -> dict[str, Any]:
    record = json.loads((root / HANDOFF).read_text(encoding="utf-8"))
    current = artifact_hashes(root, include_brief=record.get("publication") != "pending")
    if record.get("schema") != 1 or record.get("files") != current:
        raise ValueError("The modeling handoff does not match the saved artifacts")
    return record


def export_docx(root: Path) -> dict[str, int]:
    record = _validated_handoff(root)
    if record["publication"] not in ("published", "published_with_caveats"):
        raise ValueError("The handoff has no accepted publication brief")
    output = root / "output"
    with tempfile.TemporaryDirectory(prefix=".v3_export_", dir=output) as tmp:
        staged = Path(tmp) / "publication_brief.docx"
        info = convert_md_to_docx(output / "publication_brief.md", staged)
        staged.replace(output / "publication_brief.docx")
    return info


def grade_submission(root: Path, tests: Path, logs: Path, *, offline_citations: bool = False) -> Path:
    """Run the benchmark's verifier against a disposable copy of a saved submission."""
    record = _validated_handoff(root)
    if logs.exists() or logs == root or root in logs.parents:
        raise ValueError("Grading logs must be a new directory outside the modeling workspace")
    if not tests.is_dir():
        raise ValueError("The benchmark tests directory does not exist")
    logs.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".v3_grade_", dir=logs.parent) as tmp:
        workspace = Path(tmp) / "submission"
        results = Path(tmp) / "verifier"
        for rel in record["files"]:
            source = root / rel
            target = workspace / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
        if artifact_hashes(workspace) != record["files"]:
            raise ValueError("Saved artifacts changed while preparing the grader workspace")
        command = [
            sys.executable, "-m", "dmb.harbor_adapter", "--tests-dir", str(tests),
            "--workspace-dir", str(workspace), "--output-dir", str(workspace / "output"),
            "--repo-dir", str(workspace / "repo"), "--logs-dir", str(results),
        ]
        if offline_citations:
            command.append("--offline-citations")
        subprocess.run(command, check=True)
        reward = json.loads((results / "reward.json").read_text(encoding="utf-8"))
        if "reward" not in reward or not (results / "dmb_report.json").is_file():
            raise ValueError("Benchmark verifier returned an incomplete grade")
        (results / HANDOFF).write_text(json.dumps(record, indent=2), encoding="utf-8")
        results.rename(logs)
    return logs / "reward.json"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    export = commands.add_parser("export-docx")
    export.add_argument("--app-dir", type=Path, required=True)
    grade = commands.add_parser("grade")
    grade.add_argument("--app-dir", type=Path, required=True)
    grade.add_argument("--tests-dir", type=Path, required=True)
    grade.add_argument("--logs-dir", type=Path, required=True)
    grade.add_argument("--offline-citations", action="store_true")
    args = parser.parse_args(argv)
    if args.command == "export-docx":
        print(json.dumps(export_docx(args.app_dir.resolve())))
    else:
        print(grade_submission(
            args.app_dir.resolve(), args.tests_dir.resolve(), args.logs_dir.resolve(),
            offline_citations=args.offline_citations,
        ))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
