"""Domain-agnostic Blind 3-Invariant Forensic Code-vs-Claim & Boundary Auditor.

Empirically validated in blind probes (caught seeded and latent defects with zero domain prompts).
Compressed to 3 universal scientific invariants (never grows a bug-of-the-week checklist).
Zero domain literals.
"""
from __future__ import annotations

import subprocess
import time
from pathlib import Path
from typing import Any

GENERIC_FORENSIC_PROMPT = """You are a **Domain-Agnostic Forensic Code-vs-Claim & Scientific Integrity Auditor** \
inspecting a modeling directory.

Audit the source code, data-prep builders, and frozen output JSONs against **three universal scientific invariants**, \
citing exact `file:line` references and exact JSON values for every verified discrepancy:

1. **Code-vs-Claim Fidelity & Structural Isolation:**
   Trace every major claim in the report/spec about compartments, state variables, warm-up horizons, likelihood weights,
   and structural variants straight to executing code. Flag any mismatch between prose and executed equations, any
   bundled multi-factor confounding masquerading as a one-factor comparator, or any posterior median drifting outside
   pre-screening bounds.
2. **Information & Causal Boundaries (Past, Study, and Future Decision Time):**
   Verify that information never crosses an illegal boundary in any direction:
   - *Past / Cutoff:* No post-cutoff observations, survival filters, or target-informed region/date overrides leaking
     into training covariates, holdout fits, or initialization.
   - *Study / VOI:* No fitted parameters or latent states leaking into simulated study observables (finite-sample field
     observables only).
   - *Future / Decision Time (Fog-of-War):* No simulated intervention, targeting mask, or outbreak response reading
     unobserved latent states (`true_incidence`, `hidden_state`, `true_unreached_pockets`) instead of delayed, noisy
     simulated observations.
3. **Conservation, Accounting & Multi-Scale Calibration Honesty:**
   Verify exact mass/probability conservation, zero unpropagated double-counting of datasets or intervention costs,
   valid decision-theory bounds (`EVSI_raw <= EVPI_raw`, matched study delays, explicit morbidity/adverse-event valuation,
   inclusion of all Pareto-undominated arms), and multi-scale holdout honesty (flag any fold where a composite loss
   looks strong while aggregate totals, medians, 80%/90% intervals, zero-run/lull durations, or unfitted marginals miss
   badly).

Output a brutally concise, evidence-backed forensic report (<= 1.2 pages) containing ONLY verified `file:line` and \
numeric discrepancies.
"""


def run_blind_forensic_audit(
    target_cwd: Path,
    out_md: Path,
    *,
    report_relpath: str,
    model: str = "gpt-6.3-astra",
    reasoning_effort: str = "medium",
    timeout_s: int = 240,
) -> dict[str, Any]:
    """Run read-only shell-capable Codex Forensic Auditor directly on a modeling directory."""
    t0 = time.monotonic()
    out_resolved = out_md.expanduser().resolve()
    out_resolved.parent.mkdir(parents=True, exist_ok=True)
    if out_resolved.exists():
        out_resolved.unlink()

    prompt = (
        GENERIC_FORENSIC_PROMPT
        + f"\nTarget summary/manuscript file to cross-check against code & JSONs: `{report_relpath}`.\n"
    )
    cmd = [
        "codex", "exec", "-m", model,
        "-c", f"model_reasoning_effort={reasoning_effort}",
        "--sandbox", "read-only", "--skip-git-repo-check",
        "--ephemeral", "-o", str(out_resolved), "-",
    ]
    try:
        cp = subprocess.run(
            cmd, input=prompt, cwd=str(target_cwd.expanduser().resolve()),
            capture_output=True, text=True, timeout=timeout_s,
        )
    except (FileNotFoundError, subprocess.TimeoutExpired, OSError) as exc:
        out_resolved.write_text(f"FORENSIC AUDIT FAILED: {exc}\n", encoding="utf-8")
        return {
            "auditor": "blind_forensic_codex",
            "model": model,
            "rc": 124 if isinstance(exc, subprocess.TimeoutExpired) else 127,
            "elapsed_s": round(time.monotonic() - t0, 1),
            "output": str(out_resolved),
            "chars": out_resolved.stat().st_size,
            "error": str(exc),
        }

    # Never treat stderr diagnostics as a valid audit report!
    report_txt = out_resolved.read_text(encoding="utf-8") if out_resolved.is_file() else ""
    if not report_txt.strip() and (cp.stdout or "").strip():
        report_txt = cp.stdout
        out_resolved.write_text(report_txt, encoding="utf-8")
    has_report = bool(report_txt.strip())
    rc = int(cp.returncode) if has_report else max(int(cp.returncode), 1)
    if not has_report:
        out_resolved.write_text(f"FORENSIC AUDIT EMPTY OUTPUT (rc={rc}):\n{cp.stderr or ''}\n", encoding="utf-8")
    return {
        "auditor": "blind_forensic_codex",
        "model": model,
        "rc": rc,
        "elapsed_s": round(time.monotonic() - t0, 1),
        "output": str(out_resolved),
        "chars": len(report_txt) if has_report else 0,
    }
