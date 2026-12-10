# modeling-agentic (`v3.5.3`)

Autonomous, multi-model quantitative epidemiological and health-economics modeling system. Given a plain-English policy commission (`commission.md`), `modeling-agentic` autonomously acquires primary empirical data, seals a physical out-of-sample holdout, builds and calibrates mechanistic transmission models, runs cross-family adversarial code/math/visual audits, verifies clean-room offline reproduction and claim-level provenance, and publishes an executive IMRaD brief (`publication_brief.md` / `.docx`).

Two ways to run it:
1. **Fully Autonomous Multi-Model CLI (Recommended First):** Unattended Claude + Codex multi-stage pipeline with physical holdout sealing, Consortium Box's Loop (`--mode deep`), 3-way parallel specialist critics, clean-room verifier, and crash-safe checkpoints.
2. **Interactive Claude Desktop Cowork / Claude Code Plugin:** Stage-gated human-in-the-loop desktop workflow with interactive HTML5 decision-flip sliders ([`cowork-plugin/README.md`](cowork-plugin/README.md)).

> **Living Benchmark Figures of Merit (`15` Tier-3 Tasks):** See [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md) and [`docs/benchmarks/results.json`](docs/benchmarks/results.json) for full per-task deterministic, 2-provider judge, and blinded H2H results. On the latest **`v3.5.3`** cohort (`4/4` complete so far: Global Cholera 2026, Pak–Afg Polio OOS, Brazil Dengue, Colombia 9vHPV 2026), `v3.5.3` is **`4W–0L` vs Bare** (`18–0–2`, zero axis losses out of 20 on neutral OpenAI!) and **`2W–0L–1T` vs prior `v3`** (`18–0` unanimous sweep of `data_forensics`, `model_structure`, and `uncertainty_uq`).

> **Note:** Historical `v2` YAML-DSL waterfall machinery is preserved on the `v2` branch (`v2-final` tag) for benchmark reproducibility.

---

## Part 1 — Fully Autonomous Multi-Model CLI Quickstart (5 Minutes to First Run)

### 1. Prerequisites (macOS / Linux; Windows via WSL2)
- **Python `3.10–3.14`**
- **Claude Code CLI** (`claude`) — authenticated via `ANTHROPIC_API_KEY` or `claude login`:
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
# Edit .env to add ANTHROPIC_API_KEY / OPENAI_API_KEY (or use `claude login` + `codex login`),
# and optionally set V3_BUILDER_MODEL / V3_CRITIC_MODEL for your org's available models.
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

*(Optional — Bringing Your Own Private/Local Data):* Drop CSV/JSON/Excel files into `<app-dir>/data_collected/` before starting, mention their filenames in `commission.md`, and pass `--state-dir` (or `--prepared-intake --state-dir` if you also supply `manifest.json` and `decision_contract.yaml` with `holdout_seal` rules so the host seals holdout rows before any agent touches them).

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

#### Flagship — Deep Research Mode (~4–9 hours, ~$50–$95)
Adds **Stage 1.5 Pre-Code Physics Memo** + **Parallel Cross-Family Consortium** (Claude Charter A + Codex Charter B in isolated workspaces + multimodal Mechanism Autopsy) + **Fresh-Context Box's Loop** + **Competing-Hypothesis (`H1`/`H2`) Bayesian Stacking & `EVPI_structure`** + **Stage 2a.5 Pivotal Backtrack**:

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

> **Optional Paid Live Micro-Smoke (~$10–$15, ~20–30 min, zero Docker):** To test your live Claude + Codex credentials end-to-end on a tiny synthetic 2-stratum problem before running a real study:
> ```bash
> caffeinate -i python scripts/smoke_v3.py --mode live-micro --keep-workdir --deadline 2400
> ```

---

### 6. What Happens Under the Hood (Pipeline Architecture)
See [docs/v3_architecture.md](docs/v3_architecture.md) for the full design diagram. At a high level:
1. **Stage 1 & Stage 1.25 (Acquire → Forensics → Contract → Data-Sufficiency Gate):** Decomposes claims into a required-data shopping list, fetches primary empirical streams (`v3.lib.acquire`), runs Python forensics, locks typed `primary_claims` (`empirical_forensic`, `calibration_fit`, `directional_policy`, `quantitative_policy`) + `pivotal_targets` + `holdout_seal` in `decision_contract.yaml`, and runs a cross-family data-sufficiency audit (+1 targeted top-up pass) **before** physically sealing holdout rows.
2. **Stage 1.5 & Stage 2a (Physics Memo → Consortium Box's Loop → Bayesian Calibration):** Locks dynamical signatures before coding, prototypes two orthogonal mechanistic architectures in isolated workspaces (Claude + Codex in `--mode deep`), runs a multimodal Mechanism Autopsy, and fits `H1`/`H2` on training + rolling-origin splits strictly behind the sealed holdout.
3. **Stage 2a.5 (Pre-Policy Mechanistic & Epistemic Gate):** Verifies `pivotal_targets`, visual calibration, and mechanism integrity *before* unlocking holdout. Classifies findings as `pivotal_direction`, `pivotal_magnitude`, or `non_pivotal`, runs one focused structural backtrack if needed, and blocks unsupported policy recommendations rather than letting a broken fit leak into policy conclusions.
4. **Stage 2b & Stage 3 (Policy Counterfactuals & Deterministic Clean-Room Verifier):** Unlocks holdout, evaluates locked forecasts, runs paired PSA / efficiency frontier / budget caps / sensitivity sweeps, builds `model/reproduce.py`, and verifies clean-room offline reproduction (fresh empty output dir, network & workspace-escape blocked), numerical invariants, scalar traceability, and deterministic **`output/claim_provenance.json`** checking against SHA-256 `manifest.json` and `bibliography.json`.
5. **Stage 4a, 4b & Stage 5 (3-Way Cross-Family Audit → Read-Only Publication Brief):** Runs 3 parallel read-only specialist auditors (math/code, multimodal visual calibration, policy/prose), repairs verified issues, SHA-256 locks every code/data/output artifact, and writes an honest IMRaD `output/publication_brief.md` (+ `.docx` via `--export-docx`).

---

### 7. Where to Look When a Run Finishes
Inside `--app-dir` (e.g., `./runs/my_study/`):
- **`output/publication_brief.md`** & **`output/publication_brief.docx`**: Executive IMRaD brief with inline figures, tables, and explicit scope/caveat banners.
- **`output/answer.json`**: Machine-readable headline scalars, optimal strategies, and scope declarations.
- **`output/claim_provenance.json`** & **`output/bibliography.json`**: Claim-by-claim audit trail linking every claim to SHA-256 verified files in `data_collected/`, primary literature references, and output artifacts.
- **`output/scenarios.csv`**, **`output/calibration_fit.csv`**, **`output/calibration.json`**, **`output/pivotal_target_checks.json`**, **`output/sensitivity.json`**: Full quantitative tables.
- **`output/fig*.png`**: Publication figures (`fig1_data_and_fit.png`, `fig2_model_credibility.png`, plus policy/frontier charts).
- **`model/reproduce.py`**: Clean-room offline reproduction script (`DMB_DATA_DIR=... DMB_OUT_DIR=... python model/reproduce.py`).
- **`v3_logs/v3_run_meta.json`**: Run telemetry (`status`, `publication_status`, `total_cost_usd`, `verify_ok`, `holdout_looks`, `claim_review`).
  - `publication_status = "published"`: All deterministic gates and cross-family audits passed.
  - `publication_status = "published_with_caveats"`: Clean-room verified, with specific claims scoped as directional-only or exploratory where calibration/identifiability limits applied.
  - `status = "blocked_calibration"`: Pre-holdout calibration could not support policy claims; outputs a diagnostic report with `policy_recommendation: null` and keeps the holdout sealed.

### 8. Quick Troubleshooting
- **Laptop went to sleep mid-run (macOS):** Always launch with `caffeinate -i python main.py ...` and `--state-dir`. If interrupted, resume cleanly with `--state-dir <same_dir> --resume-from calibration_review` (or `policy`).
- **`model does not exist` error:** Set `V3_BUILDER_MODEL` and `V3_CRITIC_MODEL` in `.env` to models enabled on your Anthropic/OpenAI accounts (e.g., `claude-opus-4-6` and `gpt-5.2`) and re-check with `python main.py --check`.
- **Running with only one provider (e.g., Claude only, no OpenAI key yet):** Pass `--builder claude --critic claude --critic-model <claude-model>` (cross-family Claude + Codex is strongly preferred for independent auditing, but same-family works if you only have one provider today).
- **Inspecting live progress:** Tail `<app-dir>/v3_logs/stage*.log` or check `<app-dir>/v3_logs/v3_run_meta.json` at any time.

---

## Part 2 — Interactive Claude Desktop Cowork / Claude Code Plugin
Prefer an interactive desktop workflow where you steer assumptions at every checkpoint and explore live WTP/budget sliders in a zero-CDN HTML5 workbench? See [`cowork-plugin/README.md`](cowork-plugin/README.md) (requires only Claude Desktop Cowork or Claude Code — zero Docker and optional Codex MCP).

---

## Repository Map & Running Tests
- **`v3/lib/`**: Pure-Python scientific primitives (`acquire`, `calib`, `cea`, `ensemble`, `plots`, `compute`).
- **`v3/verifier.py` & `v3/_verifier/`**: Modular deterministic exit verifier (`common`, `contract`, `calibration`, `repro`, `policy`).
- **`v3/orchestrator.py`, `v3/consortium.py`, `v3/snapshots.py`, `v3/claim_review.py`, `v3/holdout_seal.py`**: Multi-stage autonomous controller, Consortium Box's Loop, SHA-256 snapshots, provenance/triage, and physical holdout seal.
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
