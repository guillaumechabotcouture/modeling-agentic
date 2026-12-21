"""Layer-5 deterministic v5 -> DMB Harbor verifier output exporter.

Builds DMB-verifier-ready deliverables strictly from host-authored v5 receipts and
tables (`output/answer.json`, `output/scenarios.csv`, `output/calibration_fit.csv`,
`output/report.md`, and `model/reproduce.py`). Refuses symlinks on all inputs and
outputs, writes atomically, rejects stale or digest-mismatched artifacts on BLOCKED or
PUBLISHED runs, and never touches any holdout vault. Zero domain literals.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

from v3.host_cleanroom import compute_bundle_digest, read_text_nofollow, write_json_atomic, write_text_atomic
from v3.lib.dmb_format import (
    cal_fit_row as _cal_row,
    extract_holdout_metrics as _extract_holdout_metrics,
    fin_or_none as _fin,
    generate_fallback_report as _generate_fallback_report,
    int_or_none as _safe_int,
    parse_long_scenarios as _parse_long_scenarios,
    parse_wide_scenarios as _parse_wide_scenarios,
    rows_for_split as _rows_for_split,
)
from v3.schema import SchemaError

__all__ = ["export_v5_to_dmb"]

_SCENARIO_HEADER = ("scenario", "target_id", "point", "ci_low", "ci_high", "units_or_kind")
_CAL_FIT_HEADER = (
    "split", "target", "n_rows", "wape", "coverage_95", "mean_crps", "persistence_wape", "beats_persistence"
)

_REPRODUCE_TEMPLATE = '''#!/usr/bin/env python3
"""Deterministic v5 DMB reproduction verifier (never accesses holdout vaults)."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

APP_DIR = Path(__file__).resolve().parents[1]
PREFLIGHT_FLAGS = {preflight_flags!r}


def _check_regular(path: Path, label: str) -> None:
    if path.is_symlink() or not path.is_file():
        raise SystemExit(f"Missing or symlinked {{label}}: {{path}}")


def main() -> int:
    manifest = APP_DIR / "output" / "manifest.yaml"
    answer = APP_DIR / "output" / "answer.json"
    scenarios = APP_DIR / "output" / "scenarios.csv"
    _check_regular(manifest, "manifest.yaml")
    cmd = [sys.executable, "-m", "v3.host_runner", "preflight", str(APP_DIR), "--smoke", *PREFLIGHT_FLAGS]
    proc = subprocess.run(cmd, check=False)
    if proc.returncode != 0:
        raise SystemExit(proc.returncode)
    _check_regular(answer, "answer.json")
    _check_regular(scenarios, "scenarios.csv")
    parsed = json.loads(answer.read_text(encoding="utf-8"))
    if not isinstance(parsed, dict) or parsed.get("pipeline") != "v5":
        raise SystemExit("Invalid v5 output/answer.json payload")
    print(f"[reproduce] ok verdict={{parsed.get('verdict')}} state={{parsed.get('final_state')}}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''


def _refuse_symlink(path: Path, label: str) -> None:
    if path.is_symlink():
        raise SchemaError(f"Refusing symlink {label}: {path}")


def _read_json_optional(path: Path, label: str) -> dict[str, Any] | None:
    _refuse_symlink(path, label)
    if not path.exists():
        return None
    if not path.is_file():
        raise SchemaError(f"Expected regular file for {label}: {path}")
    try:
        raw = json.loads(read_text_nofollow(path))
    except Exception as exc:
        raise SchemaError(f"Invalid JSON in {label} ({path}): {exc}") from exc
    if not isinstance(raw, dict):
        raise SchemaError(f"{label} must contain a JSON object, got {type(raw).__name__}")
    return raw


def _parse_scenarios_csv(csv_path: Path) -> tuple[dict[str, dict[str, dict[str, Any]]], bool]:
    _refuse_symlink(csv_path, "output/scenarios.csv")
    if not csv_path.exists():
        return {}, False
    if not csv_path.is_file():
        raise SchemaError(f"output/scenarios.csv is not a regular file: {csv_path}")
    reader = csv.DictReader(io.StringIO(read_text_nofollow(csv_path)))
    fnames, rows = list(reader.fieldnames or ()), list(reader)
    if not rows or "scenario" not in fnames:
        return {}, True
    tgt_col = "target_id" if "target_id" in fnames else ("target" if "target" in fnames else "")
    parsed = _parse_long_scenarios(rows, tgt_col) if tgt_col else _parse_wide_scenarios(rows, fnames)
    return parsed, True


def _ensure_scenarios_csv(
    out_dir: Path,
    *,
    published: bool,
    expected_sha: str = "",
) -> tuple[Path, dict[str, dict[str, dict[str, Any]]], bool]:
    scen_path = out_dir / "scenarios.csv"
    _refuse_symlink(scen_path, "output/scenarios.csv")
    if not published:
        write_text_atomic(scen_path, ",".join(_SCENARIO_HEADER) + "\n")
        return scen_path, {}, False
    if expected_sha and scen_path.is_file():
        actual_sha = f"sha256:{hashlib.sha256(scen_path.read_bytes()).hexdigest()}"
        if actual_sha != expected_sha:
            raise SchemaError(f"output/scenarios.csv digest mismatch: {actual_sha} != {expected_sha}")
    scenarios, existed = _parse_scenarios_csv(scen_path)
    if not existed:
        write_text_atomic(scen_path, ",".join(_SCENARIO_HEADER) + "\n")
    return scen_path, scenarios, existed


def _write_calibration_fit_csv(
    out_dir: Path,
    s2a_rcpt: Mapping[str, Any] | None,
    ho_rcpt: Mapping[str, Any] | None,
    host_nums: Mapping[str, Any],
) -> Path:
    cal_path = out_dir / "calibration_fit.csv"
    _refuse_symlink(cal_path, "output/calibration_fit.csv")
    rows: list[dict[str, Any]] = []
    if isinstance(s2a_rcpt, Mapping):
        rows.extend(_rows_for_split("train", s2a_rcpt.get("train_report")))
        rows.extend(_rows_for_split("rolling", s2a_rcpt.get("rolling_report")))
    ho_rep = ho_rcpt.get("holdout_report") if isinstance(ho_rcpt, Mapping) else None
    ho_rows = _rows_for_split("holdout", ho_rep if isinstance(ho_rep, Mapping) else None)
    if not ho_rows and any(k in host_nums for k in ("R:holdout_wape", "R:holdout_coverage", "R:holdout_crps")):
        ho_rows = [_cal_row("holdout", "overall", {
            "pooled_wape": host_nums.get("R:holdout_wape"),
            "coverage_95": host_nums.get("R:holdout_coverage"),
            "mean_crps": host_nums.get("R:holdout_crps"),
        })]
    rows.extend(ho_rows)
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(_CAL_FIT_HEADER))
    writer.writeheader()
    writer.writerows(rows)
    write_text_atomic(cal_path, buf.getvalue())
    return cal_path


def _write_report_md(out_dir: Path, answer: Mapping[str, Any], *, published: bool) -> Path:
    report_path = out_dir / "report.md"
    _refuse_symlink(report_path, "output/report.md")
    if not published:
        write_text_atomic(report_path, _generate_fallback_report(answer))
        return report_path
    rendered_path = out_dir / "publication_brief_rendered.md"
    brief_path = out_dir / "publication_brief.md"
    _refuse_symlink(rendered_path, "output/publication_brief_rendered.md")
    _refuse_symlink(brief_path, "output/publication_brief.md")
    if rendered_path.is_file():
        text = read_text_nofollow(rendered_path)
    elif brief_path.is_file():
        text = read_text_nofollow(brief_path)
    else:
        text = _generate_fallback_report(answer)
    write_text_atomic(report_path, text)
    return report_path


def _write_reproduce_py(app_dir: Path, is_deep: bool) -> tuple[Path, str | None]:
    model_dir = app_dir / "model"
    _refuse_symlink(model_dir, "model directory")
    model_dir.mkdir(parents=True, exist_ok=True)
    repro_path = model_dir / "reproduce.py"
    _refuse_symlink(repro_path, "model/reproduce.py")
    write_text_atomic(repro_path, _REPRODUCE_TEMPLATE.format(preflight_flags=[] if is_deep else ["--standard"]))
    post_digest: str | None = None
    manifest_p = app_dir / "output" / "manifest.yaml"
    if manifest_p.is_file() and not manifest_p.is_symlink():
        try:
            post_digest = compute_bundle_digest(app_dir)
        except SchemaError:
            post_digest = None
    return repro_path, post_digest


def _load_supporting_receipts(
    state_dir: Path | None,
    workflow_receipt: Mapping[str, Any] | None,
) -> tuple[Mapping[str, Any] | None, Mapping[str, Any] | None]:
    wf = dict(workflow_receipt) if isinstance(workflow_receipt, Mapping) else None
    s2a: Mapping[str, Any] | None = None
    if state_dir is not None:
        st = Path(state_dir)
        _refuse_symlink(st, "state_dir")
        if wf is None:
            wf = _read_json_optional(st / "v5_workflow_receipt.json", "state_dir/v5_workflow_receipt.json")
        s2a = _read_json_optional(st / "stage2a_receipt.json", "state_dir/stage2a_receipt.json")
    if s2a is None and isinstance(wf, Mapping) and isinstance(wf.get("stage2a_receipt"), Mapping):
        s2a = wf["stage2a_receipt"]
    return wf, s2a


def _resolve_decision_and_state(
    out_dir: Path,
    wf: Mapping[str, Any] | None,
) -> tuple[Mapping[str, Any], str]:
    disk_dec = _read_json_optional(out_dir / "host_decision.json", "output/host_decision.json")
    wf_dec = wf.get("decision") if (isinstance(wf, Mapping) and isinstance(wf.get("decision"), Mapping)) else None
    if disk_dec is None and wf_dec is None:
        raise SchemaError("Missing host-authored output/host_decision.json for DMB export")
    wf_state = str(wf.get("final_state") or "").strip() if isinstance(wf, Mapping) else ""
    disk_state = str(disk_dec.get("final_state") or "").strip() if isinstance(disk_dec, Mapping) else ""
    if wf_state and wf_state != "PUBLISHED":
        return (wf_dec if wf_dec is not None else disk_dec or {}), wf_state
    if disk_state and disk_state != "PUBLISHED":
        return (disk_dec if disk_dec is not None else wf_dec or {}), disk_state
    final_state = disk_state or wf_state or "BLOCKED"
    return (disk_dec if disk_dec is not None else wf_dec or {}), final_state


def _load_published_artifacts(
    out_dir: Path,
    wf: Mapping[str, Any] | None,
    expected_digest: str,
) -> tuple[Mapping[str, Any] | None, dict[str, Any]]:
    host_nums = _read_json_optional(out_dir / "host_numbers.json", "output/host_numbers.json") or {}
    ho_rcpt = _read_json_optional(out_dir / "host_holdout_receipt.json", "output/host_holdout_receipt.json")
    if ho_rcpt is None and isinstance(wf, Mapping) and isinstance(wf.get("holdout_receipt"), Mapping):
        ho_rcpt = dict(wf["holdout_receipt"])
    if expected_digest:
        if ho_rcpt is not None:
            ho_dig = str(ho_rcpt.get("committed_digest") or "").strip()
            if ho_dig != expected_digest:
                raise SchemaError(f"host_holdout_receipt.json committed_digest {ho_dig!r} != {expected_digest!r}")
        if host_nums:
            hn_dig = str(host_nums.get("R:meta:committed_digest") or "").strip()
            if hn_dig != expected_digest:
                raise SchemaError(f"host_numbers.json R:meta:committed_digest {hn_dig!r} != {expected_digest!r}")
    return ho_rcpt, host_nums


def _build_answer_payload(
    host_dec: Mapping[str, Any],
    final_state: str,
    ho_rcpt: Mapping[str, Any] | None,
    host_nums: Mapping[str, Any],
    scen_info: tuple[Mapping[str, Any], bool],
    post_digest: str | None,
) -> dict[str, Any]:
    scenarios_map, scen_existed = scen_info
    published = final_state == "PUBLISHED"
    study_verdict = str(host_dec.get("verdict") or "WITHHELD")
    verdict = study_verdict if published else "BLOCKED"
    ho_dig = ho_rcpt.get("committed_digest") if (published and isinstance(ho_rcpt, Mapping)) else ""
    digest = str(host_dec.get("committed_digest") or ho_dig or host_nums.get("R:meta:committed_digest") or "")
    open_piv = host_dec.get("open_pivotal_findings") or []
    piv_n = len(open_piv) if isinstance(open_piv, Sequence) and not isinstance(open_piv, (str, bytes)) else 0
    answer: dict[str, Any] = {
        "schema_version": 2, "pipeline": "v5", "final_state": final_state, "verdict": verdict,
        "study_verdict": study_verdict, "committed_digest": digest, "post_export_bundle_digest": post_digest,
        "claim_tiers": dict(host_dec.get("claim_tiers") or {}),
        "holdout_metrics": _extract_holdout_metrics(ho_rcpt if published else None, host_nums if published else {}),
        "scenarios": dict(scenarios_map),
        "blocking_violations": list(host_dec.get("blocking_violations") or []),
        "open_pivotal_count": piv_n,
        "host_numbers": dict(host_nums) if published else {},
    }
    if not scen_existed:
        answer["scenarios_note"] = "No scenario projections generated (study blocked prior to holdout/scenario evaluation)."
    return answer


def _record_export_receipts(state_dir: Path | None, summary: Mapping[str, Any]) -> None:
    if state_dir is None:
        return
    st = Path(state_dir)
    rcpt_out = st / "dmb_export_receipt.json"
    _refuse_symlink(rcpt_out, "state_dir/dmb_export_receipt.json")
    write_json_atomic(rcpt_out, dict(summary))
    wf_p = st / "v5_workflow_receipt.json"
    existing = _read_json_optional(wf_p, "state_dir/v5_workflow_receipt.json")
    if existing is not None:
        write_json_atomic(wf_p, {**existing, "dmb_export": dict(summary)})


def export_v5_to_dmb(
    app_dir: Path,
    state_dir: Path | None = None,
    *,
    workflow_receipt: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Deterministically export host-verified v5 artifacts into the DMB Harbor verifier contract."""
    app = Path(app_dir)
    _refuse_symlink(app, "app_dir")
    out_dir = app / "output"
    _refuse_symlink(out_dir, "output directory")
    out_dir.mkdir(parents=True, exist_ok=True)

    wf, s2a_rcpt = _load_supporting_receipts(state_dir, workflow_receipt)
    host_dec, final_state = _resolve_decision_and_state(out_dir, wf)
    published = final_state == "PUBLISHED"
    expected_digest = str(host_dec.get("committed_digest") or "").strip()
    if published:
        ho_rcpt, host_nums = _load_published_artifacts(out_dir, wf, expected_digest)
    else:
        ho_rcpt, host_nums = None, {}

    exp_scen_sha = str(ho_rcpt.get("scenarios_sha256") or "").strip() if isinstance(ho_rcpt, Mapping) else ""
    scen_path, scenarios_map, scen_existed = _ensure_scenarios_csv(out_dir, published=published, expected_sha=exp_scen_sha)
    is_deep = bool(wf["is_deep"]) if (isinstance(wf, Mapping) and wf.get("is_deep") is not None) else True
    repro_path, post_digest = _write_reproduce_py(app, is_deep=is_deep)
    answer = _build_answer_payload(host_dec, final_state, ho_rcpt, host_nums, (scenarios_map, scen_existed), post_digest)
    answer_path = out_dir / "answer.json"
    _refuse_symlink(answer_path, "output/answer.json")
    write_json_atomic(answer_path, answer)
    cal_path = _write_calibration_fit_csv(out_dir, s2a_rcpt, ho_rcpt, host_nums)
    report_path = _write_report_md(out_dir, answer, published=published)
    summary = {
        "schema_version": 2, "final_state": answer["final_state"], "verdict": answer["verdict"],
        "committed_digest": answer["committed_digest"], "post_export_bundle_digest": post_digest,
        "answer_json": str(answer_path), "scenarios_csv": str(scen_path), "calibration_fit_csv": str(cal_path),
        "report_md": str(report_path), "reproduce_py": str(repro_path),
    }
    _record_export_receipts(state_dir, summary)
    return summary
