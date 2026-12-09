# v3 checkpoint repair plan

1. Gate primary claims before policy. Recheck calibration findings after repair, while the holdout remains sealed. Carry open findings into the policy prompt and final brief with their affected claims. Keep builder statements and generic verifier passes separate from specific closure evidence.
2. Reuse the same stage functions for normal runs and checkpoint continuation. Persist named calibration-review and policy checkpoints, their provenance, review state, and existing telemetry. Reject mismatched inputs and reuse the irreversible holdout ledger.
3. Add intake checks for claim evidence and support prepared, host-sealed inputs before exploratory analysis. Expose partial sealing as exploratory validation. Put recurring eligibility and price arithmetic into deterministic functions.
4. Track modeling, artifact export, and grading independently. Make grading retryable against the saved submission. Rehearse the lifecycle in Harbor before a full wave.
5. Replay the archived cases, including unsupported closure and unaffected-claim controls. Check an interrupted run against an uninterrupted run. Use a live reviewer and a prospective blinded case for the subsequent model-quality A/B.

Use the Typhoid checkpoint as the first acceptance case. The paired-cluster likelihood repair must be assessed before policy. The indirect-effect finding must retain its uncertainty, and the independent ranking must remain available.

## Running and resuming

Use `--state-dir` with a private directory outside the workspace and collected logs. A run with persistent state writes `calibration_review` before the pre-policy review and `policy` after it. Pass `--resume-from calibration_review` or `--resume-from policy` with the same workspace, commission, mode, and state directory. A new agent session reads the restored workspace on its first turn. The run retains the stage and cost records through the chosen checkpoint. After unlock, the calibration checkpoint is ineligible and policy can be retried with the original holdout ledger. The state directory must survive the container if you intend to resume on a replacement container at the same workspace path.

Use `--prepared-intake` to validate a staged manifest and apply the complete declared seal before any agent runs. Supply training-safe forensics and keep holdout outcomes out of the instruction, contract prose, and auxiliary files. This mode uses the staged data in place of autonomous acquisition. In ordinary acquisition, the seal applies after Stage 1. A partial seal or repeated post-unlock model evaluation is surfaced as exploratory validation.

The pre-policy gate requests one repair from the initial critiques. It can request one further focused repair when its specialist identifies a concrete fix and check. Closure requires the finding ID, a specific observation, and a workspace artifact whose hash the harness records. The engine records status and cost in `v3_run_meta.json`. Verification still owns the deterministic checks and reviewers still own the scientific judgment.

Failed calibration stays eligible for diagnosis and bounded repair. If verification still fails, the run records `blocked_calibration` before holdout unlock or policy analysis. Resume from `calibration_review` to revisit the fit. The policy checkpoint is written after a passing calibration verifier.

## Recovering downstream work

The engine writes `v3_handoff.json` for the modeling result independently of the Word export and Harbor grade. Run `python -m v3.handoff export-docx --app-dir <workspace>` to retry Word rendering for an accepted brief. Run `python -m v3.handoff grade --app-dir <workspace> --tests-dir <benchmark-tests> --logs-dir <new-grade-dir>` in a trusted environment with the benchmark package installed. The grader executes against a copy of the saved artifacts. A completed retry writes `reward.json` and `dmb_report.json` together, with the artifact manifest that identifies the graded submission.
