# Security Policy & Threat Model

## Reporting a Vulnerability
If you discover a security issue (credential exposure, sandbox escape, supply-chain risk, or unsafe input handling), please open a private security advisory on GitHub (`guillaumechabotcouture/modeling-agentic` → **Security → Advisories**) rather than posting exploit details in a public issue.

## Runtime Threat Model (Read Before Running Locally)
`modeling-agentic` orchestrates autonomous coding agents (`claude` and `codex`) that fetch external scientific literature/datasets and execute generated Python code to build and calibrate models:

- **Unattended builder privileges:** Builder stages invoke `claude --permission-mode=bypassPermissions` and `codex --dangerously-bypass-approvals-and-sandbox` (or `--sandbox workspace-write` where enforced) so the agent can install/run numerical solvers without human prompts.
- **Prompt-injection surface:** Stage 1 downloads external web pages, APIs, CSVs, and PDFs. Malicious or compromised external content could attempt prompt injection against the agent.
- **Recommended isolation:**
  - **Preferred:** Run unattended `--mode standard` / `--mode deep` jobs inside **ephemeral cloud VMs** (e.g., Azure Coiled via `cloud/dmb_coiled_sweep.py`) or **isolated Docker/Harbor containers** that hold only the run's API keys and no personal SSH/cloud credentials.
  - **Local laptops:** Avoid running unattended autonomous sweeps over untrusted web sources on a workstation holding sensitive `~/.ssh`, `~/.aws`, or production cloud credentials. Use a dedicated container, VM, or restricted OS user account.

## Built-In Security Controls
- **Isolated CLI homes:** Every Claude run uses a fresh `CLAUDE_CONFIG_DIR`; every Codex run uses a temporary `CODEX_HOME` cleaned up in `finally:`.
- **Credential scrubbing:** Subprocess stage logs scrub standard API key patterns (`sk-ant-*`, `sk-*`, `ghp_*`, `github_pat_*`, `AKIA*`, Azure `AccountKey=`/SAS signatures) as well as exact active secret values from the process environment (`ANTHROPIC_API_KEY`, `ANTHROPIC_AUTH_TOKEN`, `CLAUDE_CODE_OAUTH_TOKEN`, `OPENAI_API_KEY`, `GEMINI_API_KEY`, `GH_TOKEN`).
- **Cloud allowlists & upload filtering:** `cloud/vm_job.py` forwards only allowlisted secret env names; `scripts/results_store.py` refuses `.env*`, `*.pem`, `*.key`, `*credential*`, `*secret*`, `.netrc`, and `_truth/` paths and scrubs secret strings before upload.
- **Clean-room reproduction & holdout sealing:** `v3/_verifier/repro.py` runs `model/reproduce.py` in a temporary workspace with `.py` files only, SHA-256 manifest verification, stripped API secrets, blocked sockets, and blocked symlinks/path traversal.
- **SSRF / archive hygiene:** `v3/lib/acquire.py` blocks non-HTTP(S) schemes and cloud metadata / link-local endpoints (`169.254.0.0/16`, `metadata.google.internal`, `fe80::/10`); cloud tarball extractions enforce `tarfile.extractall(..., filter="data")`.
