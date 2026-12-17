# modeling-agentic (`v4.5.2`)

Autonomous, multi-model quantitative epidemiological and health-economics modeling system. Given a plain-English policy commission (`commission.md`) — and optionally your own folder of scientific papers and datasets (`--local-data-dir`, with optional `--pre-access-holdout-seal`) — `modeling-agentic` autonomously acquires primary empirical data (with persistent L1/L2 HTTP caching, OA PDF waterfall, vetted public-health APIs, and WHO IRIS / institutional grey-literature connectors), flags target-vs-borrowed geographic provenance and pre-fitting cross-stream inconsistencies, seals a physical out-of-sample holdout, prototypes and tests competing model structures in an **Upfront Model Lab** (`v4.2`), calibrates fast mechanistic and stochastic models with **adaptive tempered SMC-AMIS**, **waste-free SMC-MCMC (`waste_free_smc_mcmc`) & surrogate-accelerated SMC** (`v4.4.2`), **scoring-rule likelihoods (`scoring_rule_loglik`) / guided SMC**, **persistent worker pools**, and **`@numba.njit`** compilation (`v4.3–v4.4`), auto-emits and live-serves a zero-dependency **Calibration, Data View & Live Debug HTML Dashboard** (`output/calibration_dashboard.html` + `--serve` / `pack`, `v4.4.1–v4.4.7`), runs cross-family adversarial code/math/visual audits with per-lever billing & zero-uptake invariance checks (`v4.4.3–v4.4.6`), verifies clean-room offline reproduction and claim-level provenance, and publishes a *Lancet*-grade executive policy brief (`publication_brief.md` / `.docx`, reviewed by a zero-context Stage 5 Cold Reader) plus a separate `governance_appendix.md` with explicit knowledge-origin attribution (`Existing knowledge`, `New primary-data finding`, `Price / dose accounting`, `Calibrated model inference`).

Two ways to run it:
1. **Fully Autonomous Multi-Model CLI (Recommended First):** Unattended Claude + Codex multi-stage pipeline with persistent Stage-1 data caching & public-health connectors, physical holdout sealing, Consortium Box's Loop (`--mode deep`), 3-way parallel specialist critics, clean-room verifier, 3-axis supplementary brief assessment (`scripts/assess_briefs.py`), and crash-safe checkpoints.
2. **Interactive Claude Desktop Cowork / Claude Code Plugin:** Stage-gated human-in-the-loop desktop workflow with interactive HTML5 decision-flip sliders ([`cowork-plugin/README.md`](cowork-plugin/README.md)).

> **Living Benchmark Figures of Merit (`18` Tier-3 Tasks — `9 / 9` Prospective Post-Cutoff 2026 + `v4.2` Upfront Lab & `v4.3` Speed/Calib Sweeps):** See [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md) and [`docs/benchmarks/results.json`](docs/benchmarks/results.json) for full per-task deterministic, 2-provider judge, blinded H2H, and supplementary 3-axis brief scores. Across the `9/9` Post-Cutoff 2026 validation waves (`0` contamination, `0` critic mutations), `v4` was **`8/8` (`100%`) undefeated vs Bare on neutral `openai:gpt-6.2-sol` (`5W–0L–3T`)** with `0.83–0.99` (`EXCELLENT`) briefs vs `0.15–0.18` Bare. In the `v4.2` & `v4.3` Coiled A/B sweeps (`8/8` `rc=0`, `0/8` contamination), **`v4.2` Upfront Lab** unblocked `2/3` hard stochastic tasks (`3W–1L` vs `v4.0`, `2W–1L–1T` vs Bare, undefeated `3W–0L–5T` neutral `OAI`) and set a **new all-time Global Typhoid record (`0.953 EXCELLENT`, `5–0` shutout vs Bare)** with `$0` lab overhead on clean Round-1; **`v4.3` Speed & Calibration** achieved **`100%` (`4/4`) `@njit` + `tempered_smc_amis()` adoption** (`ESS 715–2,465`, `R-hat <= 1.012`), swept `v4.0`/`v4-clean` **`4W–0L`**, swept all 3 opponents **`2–0` unanimously on Pak–Afg Polio** (`-26%` Stage-2a time + live Azure L2 cache `126/331` hits), and set a **new all-time Sweden Pertussis raw record (`0.755`, `UNAN ACCEPTABLE`)**.

> **Note:** Historical `v2` YAML-DSL waterfall machinery is preserved on the `v2` branch for benchmark reproducibility.

---

## Part 1 — Fully Autonomous Multi-Model CLI Quickstart (5 Minutes to First Run)

### 1. Prerequisites (macOS / Linux; Windows via WSL2)
- **Python `3.10–3.14`**
- **Claude Code CLI** (`claude`) — authenticated via `ANTHROPIC_API_KEY` for direct Anthropic keys, or **`ANTHROPIC_AUTH_TOKEN`** when routing through a gateway/proxy (`ANTHROPIC_BASE_URL` set; do **not** put gateway keys in `ANTHROPIC_API_KEY`, as Claude Code ignores unapproved env API keys inside isolated per-run `CLAUDE_CONFIG_DIR` sessions and fails with `Not logged in`). `CLAUDE_CODE_OAUTH_TOKEN` from `claude setup-token` also works for isolated runs:
  ```bash
  curl -fsSL https://claude.ai/install.sh | bash
  ```
- **OpenAI Codex CLI** (`codex`, requires Node.js `>=18`) — authenticated via `OPENAI_API_KEY` or `codex login`:
  ```bash
  npm install -g @openai/codex
  ```

### 2. Clone, Install, and Configure `.env`
```bash
git clone https://github.com/guillaumechabotcouture/modeling-agentic.git
cd modeling-agentic

python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt

cp .env.example .env
# Edit .env to add ANTHROPIC_API_KEY (or ANTHROPIC_AUTH_TOKEN + ANTHROPIC_BASE_URL for gateway/proxy setups)
# and OPENAI_API_KEY (or use `codex login`), and optionally set V3_BUILDER_MODEL / V3_CRITIC_MODEL.
```

> **Note on Model IDs:** By default `v3` uses `claude-fable-5-2` (builder) and `gpt-rosalind-astra` → `gpt-6.2-sol-healthcare` (critic/fallback). If your account uses standard public models, set these once in `.env`:
> ```bash
> V3_BUILDER_MODEL=claude-opus-4-6
> V3_CRITIC_MODEL=gpt-5.2
> V3_CRITIC_FALLBACK_MODEL=gpt-5.2
> ```
> `python main.py` loads `./.env` automatically (without overwriting shell-exported environment variables).

### 3. Verify Your Machine in 2 Seconds (`$0.00`)
```bash
# 1) Pre-flight environment, CLI binary, auth, and model check:
python main.py --check

# 2) Zero-dollar package, verifier, holdout-seal, and Cowork bundle check:
python scripts/smoke_v3.py --mode replay
```
Fix any `[FAIL]` lines reported by `python main.py --check` before launching a live run.

---

### 4. Write Your Policy Commission (`commission.md`)
Create a concise Markdown file describing the decision question, target population/geography, comparator arms, time horizon, perspectives, budget constraints, and any data exclusions or cutoffs. Example:

```markdown
# Policy Commission
Evaluate whether introducing Strategy B (targeted high-risk rollout) vs. Strategy C
(universal rollout) vs. Status Quo (Strategy A) is cost-effective over a 10-year horizon
in [Country/Region].

- **Perspectives:** Health-system and societal (2024 US$, 3% discount rate; 0%/5% sensitivity)
- **Key deliverables:** Calibrated mechanistic model against primary surveillance & clinical trial
  benchmarks, out-of-sample temporal holdout validation, efficiency frontier, budget-cap feasibility
  under an annual ceiling of $X million, and threshold product price analysis.
- **Constraints:** Use primary public surveillance/census sources; document all assumptions and
  explicitly flag any claim not supported by the calibrated fit.
```

### 4b. Bringing Your Own Folder of Scientific Papers & Datasets (`--local-data-dir`)
Point `--local-data-dir` at any local folder (nested subfolders supported) containing PDF scientific papers, CSV/TSV/Excel/JSON datasets, or notes. `modeling-agentic` securely copies approved files into `data_collected/local_inputs/` (skipping dotfiles/symlinks, computing SHA-256 hashes into `manifest.json`, and honoring optional `--local-data-exclude-regex` blinding filters) and automatically injects a Stage-1 file inventory so the agent extracts PDF text/tables (`extract_pdf_text_and_tables`), runs Python forensics on your datasets, and cites them as primary evidence.

```bash
# Local run over a custom question + folder of papers & datasets:
caffeinate -i python main.py \
  --instruction-file ./commission.md \
  --local-data-dir /path/to/papers_and_datasets \
  --app-dir ./runs/my_study \
  --state-dir ./runs/my_study_state \
  --mode deep \
  --export-docx

# Dedicated 16-vCPU Azure Coiled VM run over the same custom question + folder:
~/.venvs/ma-coiled/bin/python cloud/dmb_coiled_sweep.py launch \
  --sweep my-study \
  --instruction-file ./commission.md \
  --local-data-dir /path/to/papers_and_datasets \
  --mode deep
```

*(Note: `--local-data-dir` must live outside `--app-dir`. If you instead supply a pre-built `data_collected/` + `manifest.json` + `decision_contract.yaml` with `holdout_seal` rules, use `--prepared-intake --state-dir`.)*

---

### 5. Launch an Autonomous Multi-Model Run

#### Recommended First Run — Standard Mode (~1–2 hours, ~$15–$35)
Single structural family + full Stage 1 shopping-list acquisition + Stage 1.25 cross-model Data-Sufficiency Gate + physical holdout seal + Stage 2a.5 pre-policy gate + 3-way parallel Codex critics + clean-room verifier + SHA-256 locked IMRaD `.docx` brief:

```bash
# On macOS, prefix with `caffeinate -i` so your laptop does not sleep mid-run!
caffeinate -i python main.py \
  --instruction-file ./commission.md \
  --app-dir ./runs/my_study \
  --state-dir ./runs/my_study_state \
  --mode standard \
  --export-docx
```

#### Flagship — Deep Research Mode (~3.5–8 hours, ~$50–$95)
Adds **Stage 1.5 Pre-Code Physics Memo** + **Parallel Cross-Family Consortium & Bounded Upfront Model Lab** (Claude Charter A + Codex Charter B in isolated workspaces, multimodal Mechanism Autopsy, and up to `--max-upfront-lab-rounds 2` waves of rapid structural probes before full calibration) + **Tempered SMC-AMIS (`v3.lib.calib.tempered_smc_amis`), persistent worker pools, & optional `@numba.njit` kernels** + **Competing-Hypothesis (`H1`/`H2`) Bayesian Stacking & `EVPI_structure`** + **Stage 2a.5 Pivotal Backtrack**:

```bash
caffeinate -i python main.py \
  --instruction-file ./commission.md \
  --app-dir ./runs/my_study_deep \
  --state-dir ./runs/my_study_deep_state \
  --mode deep \
  --export-docx
```

#### Useful CLI Flags
| Flag | What it does |
|---|---|
| `--check` | Zero-dollar pre-flight check of Python deps, `claude`/`codex` CLIs, auth, and models |
| `--env-file PATH` | Load a specific `.env` file (repeatable; `./.env` is auto-loaded) |
| `--builder claude\|codex` | Choose primary modeling scientist (`default: claude`) |
| `--builder-model MODEL` | Override builder model (or set `V3_BUILDER_MODEL` in `.env`) |
| `--critic codex\|claude` | Choose cross-family adversarial critic (`default: codex`) |
| `--critic-model MODEL` | Override primary critic model (or set `V3_CRITIC_MODEL` in `.env`) |
| `--critic-fallback-model MODEL` | Automatic fallback if primary critic model is unavailable for current auth |
| `--state-dir PATH` | Private checkpoint directory **outside** `--app-dir` (enables safe `--resume-from`) |
| `--resume-from STAGE` | Resume an interrupted run from `intake`, `calibration_review`, or `policy` |
| `--max-budget-usd FLOAT` | Optional per-call USD budget cap for Claude CLI (default: uncapped; stall watchdog active) |
| `--run-deadline SECONDS` | Optional total wall-clock cap (e.g., `14400` for 4h; cleanly clamps stage timeouts) |
| `--export-docx` | Render styled Word report `output/publication_brief.docx` |
| `--compute local\|auto\|coiled` | `local` forces `$0` cloud spend (default `auto` runs locally unless a Coiled cluster is configured) |
| `--acquire-cache-dir PATH` | Persistent local/L1 HTTP data-acquisition cache directory (pairs with `--acquire-cache-mode readwrite\|readonly`; Coiled sweeps default Azure Blob L2 cache to `outputs/acquire-cache`) |
| `--local-data-dir PATH` | Local folder of scientific papers (PDFs) & datasets (CSV/Excel/JSON) auto-ingested into `data_collected/local_inputs/` with a Stage-1 prompt inventory (also supported on Coiled via `cloud/dmb_coiled_sweep.py`) |
| `--local-data-exclude-regex REGEX` | Case-insensitive regex excluding matching filenames or content during `--local-data-dir` ingestion |
| `--max-upfront-lab-rounds N` | Max bounded Upfront Model Lab experimentation waves after Consortium bakeoff (`default: 2`, disable with `--no-upfront-lab`) |

> **Optional Paid Live Micro-Smoke (~$10–$15, ~20–30 min, zero Docker):** To test your live Claude + Codex credentials end-to-end on a tiny synthetic 2-stratum problem before running a real study:
> ```bash
> caffeinate -i python scripts/smoke_v3.py --mode live-micro --keep-workdir --deadline 2400
> ```

---

### 6. What Happens Under the Hood (Pipeline Architecture)
See [`docs/v4_architecture.md`](docs/v4_architecture.md) for the full design diagram, package map, and checkpoint/resume guide. At a high level:
1. **Stage 1 & Stage 1.25 (Acquire → Forensics → Contract → Data-Sufficiency Gate):** Auto-ingests any `--local-data-dir` papers/datasets with a Stage-1 prompt inventory, decomposes claims into a required-data shopping list, fetches primary empirical streams (`v3.lib.acquire`), runs Python forensics, locks typed `primary_claims` (`empirical_forensic`, `calibration_fit`, `directional_policy`, `quantitative_policy`) + `pivotal_targets` + `holdout_seal` in `decision_contract.yaml`, and runs a cross-family data-sufficiency & holdout-quality audit (+1 targeted top-up pass) **before** physically sealing holdout rows.
2. **Stage 1.5 & Stage 2a (Physics Memo → Consortium + Upfront Model Lab → Fast Bayesian Calibration):** Locks dynamical signatures before coding, prototypes two orthogonal mechanistic architectures in isolated workspaces (Claude + Codex in `--mode deep`), runs a multimodal Mechanism Autopsy + bounded Upfront Model Lab (testing structural fixes on cheap pre-holdout probes before full calibration), and fits `H1`/`H2` via `amis_imis` or `tempered_smc_amis` (backed by persistent `parallel_pool()` workers and optional `@numba.njit` stepping loops) strictly behind the sealed holdout.
3. **Stage 2a.5 (Pre-Policy Mechanistic & Epistemic Gate):** Verifies `pivotal_targets`, visual calibration, and mechanism integrity *before* unlocking holdout. Classifies findings as `pivotal_direction`, `pivotal_magnitude`, or `non_pivotal`, runs one focused structural backtrack if needed, and blocks unsupported policy recommendations rather than letting a broken fit leak into policy conclusions.
4. **Stage 2b & Stage 3 (Policy Counterfactuals & Deterministic Clean-Room Verifier):** Unlocks holdout, evaluates locked forecasts, runs paired PSA / efficiency frontier / budget caps / sensitivity sweeps, builds `model/reproduce.py`, and verifies clean-room offline reproduction (fresh empty output dir, network & workspace-escape blocked, cross-OS `V3_PARALLEL_START_METHOD=spawn` enforced), numerical invariants, scalar traceability, and deterministic **`output/claim_provenance.json`** checking against SHA-256 `manifest.json` and `bibliography.json`.
5. **Stage 4a, 4b & Stage 5 (3-Way Cross-Family Audit → Read-Only Publication Brief + Cold Reader):** Runs 3 parallel read-only specialist auditors (math/code, multimodal visual calibration, policy/prose), repairs verified issues, SHA-256 locks every code/data/output artifact, writes an honest IMRaD `output/publication_brief.md` (+ `.docx` via `--export-docx`), and runs a zero-context Stage 5 Cold Reader clarity pass to eliminate unexplained acronyms or opaque shorthand.

---

### 7. Where to Look When a Run Finishes
Inside `--app-dir` (e.g., `./runs/my_study/`):
- **`output/publication_brief.md`** & **`output/publication_brief.docx`**: Executive IMRaD brief with inline figures, tables, and explicit scope/caveat banners.
- **`output/calibration_dashboard.html`**: Standalone, zero-CDN, holdout-seal-safe interactive HTML dashboard with three views — **Calibration, Models & Weighting** (stage timeline, SMC $\beta(t)$ & AMIS ESS curves, data-stream likelihood weights, final ensemble stacking weights, Consortium → Upfront Lab → full-fit model evolution, hardest-to-fit cross-stream tension ranking, and interactive fit explorer), **Data View** (searchable `manifest.json` file catalog with clickable verified source URLs, extracted schemas/row counts, claim-to-data map, and `data_forensics.md`), and **Live Debug & Blockers** (active stage heartbeat, verifier gates, pivotal target checks, critic HIGH findings, orchestrator `decision_trace.jsonl` keep/rollback trail, and secret-scrubbed log tail). See Section 7b below to run it live or share bundles with colleagues.
- **`output/answer.json`**: Machine-readable headline scalars, optimal strategies, and scope declarations.
- **`output/claim_provenance.json`** & **`output/bibliography.json`**: Claim-by-claim audit trail linking every claim to SHA-256 verified files in `data_collected/`, primary literature references, and output artifacts.
- **`output/scenarios.csv`**, **`output/calibration_fit.csv`**, **`output/calibration.json`**, **`output/pivotal_target_checks.json`**, **`output/sensitivity.json`**: Full quantitative tables.
- **`output/fig*.png`**: Publication figures (`fig1_data_and_fit.png`, `fig2_model_credibility.png`, plus policy/frontier charts).
- **`model/reproduce.py`**: Clean-room offline reproduction script (`DMB_DATA_DIR=... DMB_OUT_DIR=... python model/reproduce.py`).
- **`v3_logs/v3_run_meta.json`**: Run telemetry (`status`, `publication_status`, `total_cost_usd`, `verify_ok`, `holdout_looks`, `claim_review`).
  - `publication_status = "published"`: All deterministic gates and cross-family audits passed.
  - `publication_status = "published_with_caveats"`: Clean-room verified, with specific claims scoped as directional-only or exploratory where calibration/identifiability limits applied.
  - `status = "blocked_calibration"`: Pre-holdout calibration could not support policy claims; outputs a diagnostic report with `policy_recommendation: null` and keeps the holdout sealed.

### 7b. Live Progress Dashboard & Sharing Finished Run Bundles with Colleagues (`v4.4.7`)
You can inspect both **in-progress (live)** and **finished** runs in a browser — either locally over a read-only loopback server (`127.0.0.1`, auto-refreshing in place while preserving tabs, filters, and scroll position) or via a zero-install standalone `.html` file.

#### Watching Live or Finished Runs Locally
```bash
# Watch all active and recent Coiled sweeps side by side (auto-discovers running jobs first):
python3 cloud/dmb_coiled_sweep.py live --all --open

# Compare specific Coiled sweeps (live or finished):
python3 cloud/dmb_coiled_sweep.py live --sweep run-a --sweep run-b --open

# Inspect a single local main.py run (live or finished):
python3 -m v3.calibration_dashboard --app-dir ./runs/my_study --log-dir ./runs/my_study/v3_logs --serve --open

# Export a standalone offline multi-run comparison HTML (no server needed to view):
python3 -m v3.calibration_dashboard --sweep-dir /path/to/run_a --sweep-dir /path/to/run_b --out ./comparison.html
```

#### Exporting a Clean, Secret-Free Run Bundle for Colleagues
Pack any finished (or blocked) run or sweep into a compact, secret-scrubbed, holdout-seal-safe `.zip` (strips `.pkl`/`.numba_cache`/`__pycache__` caches, `.env`/secret files, and symlinks; includes a root `calibration_dashboard.html` plus `vm_jobs/.../out/{app,v3_logs}`):

```bash
# From a Coiled sweep (add --include-media to also bundle raw PDFs/XMLs from data_collected/):
python3 cloud/dmb_coiled_sweep.py pack --sweep my-sweep-a --sweep my-sweep-b --out ./my_study_bundle.zip

# Or from any local main.py run:
python3 -m v3.calibration_dashboard --app-dir ./runs/my_study --log-dir ./runs/my_study/v3_logs --pack-bundle ./my_study_bundle.zip
```

#### Colleague Viewer Quickstart (Zero API Keys, Zero Claude/Codex CLI)
After unzipping `my_study_bundle.zip` (`unzip my_study_bundle.zip`):
- **Option A — Zero install:** Double-click `my_study_bundle/calibration_dashboard.html` in any browser (works completely offline with all 3 tabs: Calibration, Data View, and Debug & Blockers).
- **Option B — Interactive local viewer (Python 3.10+, only `pyyaml` needed):**
  ```bash
  git clone https://github.com/guillaumechabotcouture/modeling-agentic.git
  cd modeling-agentic
  python3 -m venv .venv && source .venv/bin/activate
  pip install pyyaml

  # Open the unzipped bundle (or any shared <job_id>/ or sweep directory) in your browser:
  python3 -m v3.calibration_dashboard --sweep-dir /path/to/my_study_bundle --serve --open
  ```

### 8. Quick Troubleshooting
- **Laptop went to sleep mid-run (macOS):** Always launch with `caffeinate -i python main.py ...` and `--state-dir`. If interrupted, resume cleanly with `--state-dir <same_dir> --resume-from calibration_review` (or `policy`).
- **Gateway / proxy `Not logged in` error despite `--check` passing:** If `ANTHROPIC_BASE_URL` is set, move your gateway key from `ANTHROPIC_API_KEY` to `ANTHROPIC_AUTH_TOKEN` (and unset `ANTHROPIC_API_KEY`). Isolated per-run `CLAUDE_CONFIG_DIR` directories do not carry interactive approvals for non-standard `ANTHROPIC_API_KEY` values, whereas `ANTHROPIC_AUTH_TOKEN` works directly.
- **`model does not exist` error:** Set `V3_BUILDER_MODEL` and `V3_CRITIC_MODEL` in `.env` to models enabled on your Anthropic/OpenAI accounts (e.g., `claude-opus-4-6` and `gpt-5.2`) and re-check with `python main.py --check`.
- **Running with only one provider (e.g., Claude only, no OpenAI key yet):** Pass `--builder claude --critic claude --critic-model <claude-model>` (cross-family Claude + Codex is strongly preferred for independent auditing, but same-family works if you only have one provider today).
- **Inspecting live progress:** Run `python3 -m v3.calibration_dashboard --app-dir <app-dir> --log-dir <app-dir>/v3_logs --serve --open` (or `python3 cloud/dmb_coiled_sweep.py live --all --open` for Coiled sweeps), or tail `<app-dir>/v3_logs/stage*.log`.
- **Security & unattended isolation:** Autonomous runs invoke `claude`/`codex` with shell execution enabled while fetching external data; for unattended runs over untrusted web sources, prefer ephemeral Coiled VMs or containers over a personal laptop holding sensitive credentials. See [`SECURITY.md`](SECURITY.md).

---

## Part 2 — Interactive Claude Desktop Cowork / Claude Code Plugin
Prefer an interactive desktop workflow where you steer assumptions at every checkpoint and explore live WTP/budget sliders in a zero-CDN HTML5 workbench? See [`cowork-plugin/README.md`](cowork-plugin/README.md) (requires only Claude Desktop Cowork or Claude Code — zero Docker and optional Codex MCP).

---

## Repository Map & Running Tests
- **`v3/lib/`**: Pure-Python scientific primitives (`acquire`, `calib`, `cea`, `ensemble`, `plots`, `compute`).
- **`v3/verifier.py` & `v3/_verifier/`**: Modular deterministic exit verifier (`common`, `contract`, `calibration`, `repro`, `policy`).
- **`v3/orchestrator.py`, `v3/consortium.py`, `v3/snapshots.py`, `v3/claim_review.py`, `v3/holdout_seal.py`**: Multi-stage autonomous controller, Consortium Box's Loop, SHA-256 snapshots, provenance/triage, and physical holdout seal.
- **`v3/brief_format.py`, `v3/brief_assessment.py`, `v3/calibration_dashboard.py`, `v3/schematic.py`, `scripts/assess_briefs.py`**: *Lancet*-grade policy brief & Governance Appendix formatter with knowledge-origin attribution, standalone human-facing Calibration & Data View HTML dashboard + open-discovery critic orientation index, Fig. 1 schematic generator, and orthogonal 3-axis supplementary brief scorer.
- **`v3/adapters/`**: `claude_cli.py`, `codex_cli.py`, `_proc.py` (stall watchdog + process-tree CPU monitor).
- **`v3/publish.py`** & **`v3/harbor_agent.py`**: IMRaD `.docx` publisher and Harbor benchmark adapter.
- **`cowork-plugin/`** & **`scripts/build_cowork_plugin.py`**: Interactive Claude Cowork plugin and packager.

```bash
# Run full test suite (zero LLM calls, ~30s)
pytest -q tests/

# Or run individual self-tests directly (same commands run in GitHub Actions CI)
python main.py --self-test
python tests/test_v3_lib.py --self-test
python tests/test_v3_verifier.py --self-test
python tests/test_v3_orchestrator.py --self-test
python tests/test_v3_harbor_and_compute.py --self-test
python tests/test_v3_ensemble.py --self-test
python tests/test_v3_review_hardening.py --self-test
python tests/test_cowork_plugin.py --self-test
```
