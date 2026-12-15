# `modeling-agentic` — Living Benchmark Figures of Merit

Last updated: **2026-12-15** · Machine-readable ledger: [`docs/benchmarks/results.json`](benchmarks/results.json)

This scorecard tracks verified end-to-end Tier-3 autonomous modeling results across **18 real-world epidemiological & health-economics tasks** spanning three evaluation splits:
1. **Prospective Post-Cutoff 2026 Blind Human-Study Replications (`9` tasks):** Peer-reviewed human modeling studies published after model training cutoffs (evaluated post-hoc against published results with strict zero-contamination blinding)
2. **Out-of-Sample (`5` tasks):** Pakistan–Afghanistan Polio, Ethiopia Measles, US AMR Gonorrhea, South Africa HIV, Pakistan HCV
3. **In-Sample (`4` tasks):** Brazil Dengue, India TB, RSV Infant, Nigeria Malaria

---

## 1. Latest Releases: `v4.2` Upfront Model Lab & `v4.3` Speed, Calibration, & Cloud Cache (`2026-12-15`)

Key architectural upgrades merged into `main` (`v4.3.0`):
- **Conditional Upfront Model Lab (`v4.2`):** When Round-1 Consortium detects a structural/stochastic failure, runs up to 2 bounded waves of parallel prototype probes + a Wave-1 Autopsy critic before committing to full calibration (`$0` overhead when Round-1 passes).
- **Fast Calibration & JIT Acceleration (`v4.3`):** Added `tempered_smc_amis()` with probit transforms, scope-managed persistent `parallel_pool()`, optional `@numba.njit` inner loops (`100%` `4/4` adoption across `v4.3` Coiled runs), `--local-data-dir` local paper/dataset auto-inventory + Coiled upload, and default Azure Blob L2 acquisition caching (`outputs/acquire-cache`, verified live at `126/331` Stage-1 HTTP hits).
- **Pre-Merge `v4.3.0` Polish (`3a4fa4e5` / `230968f7`):** Enforced `V3_PARALLEL_START_METHOD=spawn` in clean-room Stage-3 & in-VM `reproduce.py` verification (closing the Linux `fork` vs macOS `spawn` repro crash seen on `69b6` & `357d`), extended `stage2a_verdict` / `ready_for_holdout_unlock` enforcement in Guard #1 (closing `1b9b`), exempted benign non-refit `False` attestations / draw counts in `holdout_seal.py`, and emitted a pre-holdout `model/reproduce.py` preserved on blocked exits.

**Headline Results Across `v4.2` (`4/4` `rc=0`) and `v4.3` (`4/4` `rc=0`) Coiled Sweeps (`0/8` Contamination, `0` Critic Mutations):**
- **`v4.2` Upfront Lab (`4` tasks):** Unblocked **`2/3`** of `v4.0`'s hard stochastic refusals (Ethiopia Measles & Tanzania Malaria), added **`$0` lab overhead** on clean Typhoid while setting a **NEW ALL-TIME TYPHOID RECORD (`0.953 EXCELLENT`, `2–0` vs `v4.0`, `5–0` shutout vs Bare)**, went **`3W–1L` vs `v4.0`**, **`2W–1L–1T` vs Bare**, and was **UNDEFEATED (`3W–0L–5T`) on strictly neutral `openai:gpt-6.2-sol` across all `8/8` matchups**.
- **`v4.3` Speed & Calibration (`4` tasks):** **`100%` (`4/4`) `@njit` + `tempered_smc_amis()` adoption** (`ESS 715–2,465`, `R-hat <= 1.012`), **UNDEFEATED `4W–0L–0T` sweep vs `v4.0`/`v4-clean`**, **Pak–Afg Polio (`6dd1`) swept ALL 3 opponents `2–0` unanimously (`v4.2`, `v4.0`, and Bare; `6–0` votes)** with `-26%` faster Stage 2a (`216m` vs `291m`) and live Azure L2 cache (`126/331` hits), and **Sweden Pertussis (`69b6`) set a NEW ALL-TIME RAW RECORD (`0.755`, `UNAN ACCEPTABLE`, `1.000` Brief Clarity)** while Tanzania Malaria (`357d`) cut API spend `-30%` vs `v4.0` (`$119.11`, `ESS 2,465`). *(Wall clock remained `7.7–11.4h` because agents reinvested `10–50×` faster `@njit` kernels into heavier 256-particle SMC filters and `60–75%` of wall time is LLM turn latency.)*

| Cohort | Task (`Trial`) | Cost / Wall | Lab / `@njit` / SMC / Cache | Det. `Raw / Gated / Living` | 2-Provider Judge (`Anth / OAI`) | H2H vs `v4.0` / `v4-clean` | H2H vs Bare (`Anth / OAI`) | Supp. 3-Axis |
|---|---|---:|---|---|---|---|---|---:|
| **`v4.2`** | **Global Typhoid TCV** (`31dc`) | `$81.81` / `6.5h` | Lab **`skipped` (`$0`)** · `6/6` hyg · `4,080/4,080` | **`0.933 / 0.933 / 0.953`** (**RECORD `EXC`!**) | **`ACCEPTABLE`** (`0` FM BOTH; `Anth GOOD`) | **WIN `2–0`** (unanimous) | **WIN `2–0`** (**`5–0` shutout!**) | `0.820` |
| **`v4.2`** | **Ethiopia Measles** (`d7ed`) | `$90.06` / `8.1h` | Lab **2 waves (`$5.75`) → UNBLOCKED** · `6/6` hyg | **`0.723 / 0.497 / 0.643`** (`acc`) | **UNAN `ACCEPTABLE`** (`4/4` caught) | **WIN `1–0–1`** (`4–1` axes) | **WIN `1–0–1`** (**`5–0` consensus!**) | `0.881` |
| **`v4.2`** | **Tanzania Malaria** (`1b9b`) | `$137.50` / `11.4h` | Lab **2 waves (`$7.43`) → UNBLOCKED** (`-19%` vs `v4.0`) | **`0.704 / 0.626 / 0.714`** (`GOOD`) | **UNAN `ACCEPTABLE`** (`df/uq GOOD`) | **WIN `1–0–1`** (`3–2` axes) | `0–1–1` (**`OAI TIE`**, won `df/ms`) | `0.793` |
| **`v4.2`** | **Pak–Afg Polio** (`0bd3`) | `$143.01` / `7.6h` | Lab 2 waves (`$6.01`) · `blocked_cal` (`looks=0`) | `0.367 / 0.273 / 0.395` (`0` contam) | `unacc` (abstention; `df=GOOD`, `5/5`) | `0–1–1` (`OAI TIE`, won `df/pu`) | **`TIE 1–1`** (**OAI MOD WIN BOTH!**) | `0.786` |
| **`v4.3`** | **Pak–Afg Polio** (`6dd1`) | **`$128.15`** / **`7.7h`** | **`11 @njit` · `8 SMC`** · `ESS 1,503` · **S2a `-26%`** · **Cache `126/331`** | **`0.426 / 0.321 / 0.414`** (`looks=0`, `11/11` prov) | `unacc` (abstention; `df=GOOD`, `5/5`) | **WIN `2–0` vs `v4.0` AND `2–0` vs `v4.2`!** | **WIN `2–0` UNANIMOUS** (OAI `DECISIVE`) | `0.810` |
| **`v4.3`** | **Sweden Pertussis** (`69b6`) | `$147.82` / `10.9h` | **`8 @njit` · `4 SMC`** · `ESS 722` · `R̂ 1.012` | **`0.755 / 0.389* / 0.572*`** (**RECORD raw!**) | **UNAN `ACCEPTABLE`** (`0` unacc axes) | **WIN `1–0–1`** vs `v4-clean` | `0–1–1` (`OAI TIE`, won `3–2` axes) | `0.869` |
| **`v4.3`** | **Tanzania Malaria** (`357d`) | **`$119.11`** / `11.4h` | **`1 @njit` · `31 SMC`** · **`ESS 2,465`** (`-30%` cost) | `0.490 / 0.344* / 0.533*` (Linux `verify_ok`) | Split (`Anth ACC`, `df/uq GOOD`) | **WIN `1–0–1`** vs `v4.0` (`3–2` axes) | `0–2` (won `df` unanimously) | `0.823` |
| **`v4.3`** | **Ethiopia Measles** (`1117`) | `$122.47` / `9.3h` | **`8 @njit` · `5 SMC`** (256-particle PF) · `ESS 715` | `0.416 / 0.329 / 0.414` (`looks=0`, `9/9` prov) | `unacc` (abstention; `df=GOOD`, `4/4`) | **WIN `2–0` vs `v4.0`** (`0` losses) | `0–1–1` (**`OAI TIE`**, `A MOD 4–1` fwd) | `0.864` |

*\*`v4.3` Pertussis `69b6` and Malaria `357d` (`586ba5ce`) hit a Linux `fork` vs macOS `spawn` worker-global `KeyError` during local macOS re-grading (affecting `gated`/`living`); fixed pre-merge in `v4.3.0 @ 3a4fa4e5` by enforcing `V3_PARALLEL_START_METHOD=spawn` during Stage-3 clean-room verification.*

---

## 2. `v4.0` / `v4.1` Prospective Post-Cutoff 2026 Validation Waves (`2026-12-13–14`)

Key architectural upgrades in `v4.0` → `v4.1`:
- **Lean `v4` Core (`-3.8k` LOC vs `v3.7`, `-15.3k` vs prototype `v4-lean`):** Unified Stage 2a.5 repair pass with clean-calibration acceptance & hard-monotonicity rollback (Guard #1), bibliography post-cutoff year gate (Guard #2), strict single-look holdout auditing (`holdout_seal_audit.json`), and clean *Lancet*-grade executive briefs + separate `governance_appendix.md` + Fig. 1 schematics.
- **Upgraded Stage-1 Data Acquisition (`19016c3e`):** Persistent L1/L2 HTTP acquisition cache, OA PDF waterfall, Wayback/JATS/bioRxiv/medRxiv resilient fetch, and vetted public-health connectors (WHO GHO/WIISE, UNICEF SDMX, CDC SODA/WONDER, HDX, World Bank, NASA POWER).
- **Orthogonal 3-Axis Brief Assessment (`58590777`, `scripts/assess_briefs.py`):** Deterministic offline evaluation of Brief Clarity & Visual Communication, Holdout & Epistemic Discipline, and Decision-Space Cartography (`v4` completed briefs: **`0.83–0.99`** vs `0.63–0.67` `v3.7.1` and `0.15–0.18` Bare).
- **`v4.1` Epistemic & Portability Fixes (`1d1023a9`):** Eliminated blanket Stage-5 Exploratory claim-tier collapse from unmapped sensitivity flip registers, added explicit `Origin & How Achieved` knowledge-separation attribution (`Existing knowledge` / `New primary-data finding` / `Price / dose accounting` / `Calibrated model inference`), and guarded `os.sched_getaffinity` cross-OS portability.

**Headline Across All `9 / 9` Prospective Post-Cutoff 2026 Studies (`v4-main-wave2` [5] + `v4-clean` [4], `0 / 9` Contamination, `0` Critic Mutations):**
- **Completion & Honest Refusal:** **`8 / 9` completed Stage 5** + `1 / 9` honest `blocked_calibration` refusal on Tanzania Malaria (`e4a2`, `holdout_looks = 0`, zero overconfident wrong policy calls).
- **2-Provider Standalone (`8` Completed 2026 Runs):** **`7 / 8` consensus `ACCEPTABLE`** (`8 / 8` Anthropic `ACCEPTABLE/GOOD`, `0` failure modes across all `4 / 4` `v4-main-wave2` completions!).
- **Blinded H2H vs Bare `claude-fable-5-2` (`8` Completed 2026 Runs):** **`8 / 8` (`100%`) UNDEFEATED on strictly neutral `openai:gpt-6.2-sol` (`5W–0L–3T`)** — including **`4 / 4` (`100%`, `3W–0L–1T`, `18W–0L–2T` axes, ZERO axis losses!)** on `v4-main-wave2`!
- **IDM OOS Stress Tests (`Polio 02b9` & `Measles 3c27`):** Both issued clean `blocked_calibration` honest refusals (`holdout_looks = 0`, `0` contam; neutral OpenAI still scored **both** `TIE` vs Bare!) after failing Round-1 Consortium (`NEITHER_REPLACE_SKELETON`) — matching Tanzania (`3 / 3 = 100%`) and motivating `v4.2`'s Conditional Upfront Experimentation Lab.

| Split | Task (`v4` Trial) | Cohort | Cost / Wall | Seal & Provenance | Det. `Raw / Gated / Living` | 2-Provider Judge (`Anth / OAI`) | Blinded H2H vs Bare (`Anth / OAI`) | Supp. 3-Axis Brief |
|---|---|---|---:|---|---|---|---|---:|
| Post-2026 (#1) | **Global Cholera OCV** (`6346`) | `v4-main-wave2` | `$154.82` / `10.3h` | `looks = 2` (`8,076` rows) · `517` files · `5/5` piv PASS | `0.603 / 0.063* / 0.322*` (`6/6` hyg `1.0`, `281/282` repro, `craft 0.925`) | Split (`0` FM BOTH!) · `Anth: acc (df/uq EXC)` / `OAI: unacc` | **`TIE 0–0–2` (`4–0–1` axes won, `0` losses! OAI `A MOD 5–0` fwd)** | **`0.881`** (`good`) |
| Post-2026 (#2) | **Global Typhoid TCV** (`923c`) | `v4-main-wave2` | **`$59.57`** / **`4.2h`** | `looks = 2` (`131` rows) · `225` files · `184` Codex cmds | **`0.910 / 0.910 / 0.915`** (**ALL-TIME RECORD `EXC`!** `6/6` hyg, `8,617/8,617`) | **`ACCEPTABLE`** · **UNAN `df = EXC`!** · `Anth: GOOD 5/5` / `OAI: acc (0 FM)` | **WIN `2–0` (`5–0` PERFECT SHUTOUT!)** | **`0.827`** (`v4.1`: `0.847`) |
| Post-2026 (#3) | **Kerala Rabies PrEP/PEP** (`7eca`) | `v4-clean` | **`$66.07`** / `6.3h` | **STRICT `looks = 1`** (`90` rows) · `31/31` cit | **`0.743 / 0.492 / 0.644`** (`6/6` hyg `1.0`, `craft 1.000 EXC`, WAPE `0.289`) | **`ACCEPTABLE`** (`0` FM BOTH!) · `Anth: GOOD 5/5` / `OAI: acc (3/3 caught)` | `0–1–1` (**`OAI TIE`**, won `3–1–1` axes `ms/uq/cp`) | **`0.974`** (`EXC`) |
| Post-2026 (#4) | **Colombia 9vHPV** (`6032`) | `v4-main-wave2` | `$95.19` / `7.7h` | **STRICT `looks = 1`** (`708` rows) · **Guard #2 `0` contam** | `0.736 / 0.058* / 0.334*` (Linux `verify_ok=True`, `craft 0.978 EXC`) | **`ACCEPTABLE`** (`0` FM BOTH!) · `Anth: GOOD 5/5` / `OAI: acc` | **WIN `2–0` (`5–0` PERFECT SHUTOUT!)** | **`0.913`** (`v4.1`: `0.957`) |
| Post-2026 (#5) | **Sweden Pertussis** (`401d`) | `v4-clean` | `$95.87` / `8.1h` | `looks = 2` (`399` rows) · `45` cit `20/20` | `0.670 / 0.230 / 0.461` (`6/6` hyg `1.0`, `200/200` repro, `craft 1.000 EXC`) | **UNAN `ACCEPTABLE`** (`0` unacc axes! `df/uq = GOOD`) | `0–1–1` (**`OAI TIE`**, won `df` & `uq`) | **`0.968`** (`EXC`) |
| Post-2026 (#6) | **US Chlamydia Vaccine** (`7496`) | `v4-clean` | **`$73.17`** / `6.7h` | **STRICT `looks = 1`** (`12,783` rows) · `26/26` cit | **`0.810 / 0.710 / 0.440*`** (`6/6` hyg `1.0`, `1,068/1,068`, WAPE `0.146`) | **`ACCEPTABLE`** (`0` FM OAI) · `Anth: GOOD 5/5` / `OAI: acc` | **WIN `1–0–1`** (**OAI `A` BOTH ways, `4–0–1` `0` losses!**) | **`0.973`** (`v4.1`: `1.000`) |
| Post-2026 (#7) | **US Meningococcal** (`c035`) | `v4-main-wave2` | **`$82.01`** / `5.8h` | **STRICT `looks = 1`** (`162,903` rows) · NIS-Teen `74.3%` | **`0.611 / 0.218 / 0.453`** (**RECORD gated/living!** `7,107/7,107`, `craft 1.000`) | **`ACCEPTABLE`** (`0` FM BOTH!) · `Anth: GOOD 5/5` / `OAI: acc` | **WIN `2–0` (`4–0–1`, ZERO axis losses!)** | **`0.991`** (`EXC` record!) |
| Post-2026 (#8) | **Tanzania Malaria ITN** (`e4a2`) | `v4-main-wave2` | `$170.59` / `9.9h` | **`blocked_calibration`** (`looks = 0`, `2,323` rows) | `0.382 / 0.270 / 0.339` (`0` contam, honest refusal) | `unacc` (honest abstention; **`df = GOOD`**, `8` novel) | `0–2` (abstention; **UNAN `df` WIN `4/4`**, OAI `narrow`) | **`0.788`** *(refusal)* |
| Post-2026 (#9) | **Europe Amoxicillin AMR** (`9f6b`) | `v4-clean` | `$85.23` / `8.9h` | `looks = 2` (`8,363` rows) · `48/48` cit | **`0.794 / 0.716 / 0.794`** (**ALL-TIME RECORD `GOOD`!** `7,031/7,031`, WAPE `0.213`) | **`ACCEPTABLE`** (`0` unacc axes! `Anth: GOOD df=EXC` / `OAI: acc`) | **`TIE 1–1` (NEUTRAL `OAI A` WIN BOTH WAYS!)** | **`0.968`** (`EXC`) |
| OOS (IDM) | **Pak–Afg Polio** (`02b9`) | `v4-main-oos` | `$109.99` / `9.0h` | **`blocked_calibration`** (`looks = 0`, `1,032` rows) | `0.316 / 0.191 / 0.313` (`0` contam, `361` files) | `unacc` (honest abstention; **`df = GOOD`**, `5/5` caught) | `0–1–1` (**`OAI TIE`**, won `uq` & `cp`!) | **`0.788`** *(refusal)* |
| OOS (IDM) | **Ethiopia Measles** (`3c27`) | `v4-main-oos` | `$93.57` / `9.0h` | **`blocked_calibration`** (`looks = 0`, `6,008` rows) | `0.435 / 0.329 / 0.414` (`0` contam, 16 WIISE/EPHI PDFs) | `unacc` (honest abstention; `Anth df/cp = GOOD`, `4/4` caught) | `0–1–1` (**`OAI TIE`**, won `cp`!) | **`0.788`** *(refusal)* |

*\*Notes: Cholera `6346` deterministic `gated` reflects unit/column regex parsing (`246.7M` vs raw and residual deaths `S4<S3<S2<S1`); Colombia `6032` passed Linux VM `verify_ok = True` (`83.6s`) and hit macOS-only `os.sched_getaffinity(0)` during laptop re-grading (fixed in `v4.1 @ 1d1023a9`).*

---

## 3. Historical Benchmark Peaks Across OOS & In-Sample Tasks (`v3.2–v3.7`)

All rows below had **`0.000` contamination** and **`100%` clean-room offline reproduction**.

### A. Out-of-Sample Tasks (`5` Tasks)

| Task | Peak Ver. (`Trial`) | Cost / Wall | Offline Repro | Det. `Raw / Gated / Living` | 2-Provider Judge (`Anth / OAI`) | Blinded H2H vs Bare (`Anth / OAI`) | Highlights |
|---|---|---:|---|---|---|---|---|
| **10. Pak–Afg Polio** | **`v3.5.3`** (`dorGm3f`) | `$87.26` / `7.6h` | `438/438` | **`0.598 / 0.479 / 0.635`** | **UNAN `ACCEPTABLE`** (`df=EXC`) | **WIN `2–0`** (`4–1` / **`5–0`**) | All-time Polio record; `12/12` claim provenance; `5/5` contradictions; `v3.7` (`2263`) also passed `6/6` hyg with `looks = 1`. |
| **11. Ethiopia Measles** | **`v3.2.3`** (`m4gfdzm`) | `$38.21` / `3.1h` | `PASS` (`6/6`) | `0.664 / 0.529 / 0.666` | **UNAN `ACCEPTABLE`** | **WIN `2–0`** (`WIN` / **`4–0–1`**) | `4` contradictions caught; `v3.7` (`88f8`) completed full 5-portfolio PSA with correlated missedness (`r≈0.61`). |
| **12. US AMR Gonorrhea** | **`v3.5.1 / v3.5.2`** (`osfcsdr / YECxLey`) | `$24.08` / `2.6h` | `240/240` | `0.714 / 0.578 / 0.677` | **UNAN `ACCEPTABLE`** (`4/4` caught) | `v3.2.3`: **WIN `2–0`** (**`5–0` OAI**) | Both `v3.5.1` & `v3.5.2` (`407` holdout rows sealed) unanimous `ACCEPTABLE`. |
| **13. South Africa HIV** | **`v3.2.3`** (`yaiMHEw`) | `$42.05` / `3.9h` | `1,903/1,903` | `0.786 / 0.552 / 0.660` | **UNAN `ACCEPTABLE`** (`GOOD 5/5` / `acc`) | `0–1–1` narrow (won `ms 2–0`) | `WAPE 5.5%`, all 9 provinces in 95% PI (`v0.4.1` `SvNQZma`: `0.890` `EXC`, UNAN `GOOD`, WIN `1–0–1` vs Bare). |
| **14. Pakistan HCV** | **`v3.2.2`** (`KSHJdpv`) | `$42.45` / `3.3h` | `PASS` | `0.829 / 0.575 / 0.669` | **UNAN `ACCEPTABLE`** (`GOOD 5/5` / `acc`) | **WIN `1–0–1`** (`4–1` / `tie 2–0–3`) | `0` FM; `4/4` contradictions; **WIN `2–0`** vs `v3.2.1` & **WIN `1–0–1`** vs `v0.4.1`. |

### B. In-Sample Tasks (`4` Tasks)

| Task | Peak Ver. (`Trial`) | Cost / Wall | Offline Repro | Det. `Raw / Gated / Living` | 2-Provider Judge (`Anth / OAI`) | Blinded H2H vs Bare (`Anth / OAI`) | Highlights |
|---|---|---:|---|---|---|---|---|
| **15. Brazil Dengue** | **`v3.5.3`** (`BmTMzcD`) | `$91.55` / `8.9h` | `2,418/2,418` | `0.695 / 0.496 / 0.672` | `Anth: acc` / `OAI: unacc` (`7/7` caught) | **WIN `1–0–1`** (`tie` / **`4–0–1`**) | `10/10` provenance; `4/4` pivotal (`0.59%` sero); swept `df/ms/uq` `6–0` vs `v3.2.3` (`v3.5.1` `atlasy8` UNAN `acc`, `0` FM). |
| **16. India TB (M72/BCG)** | **`v3.2.3`** (`Fi4SrW8`) | `$48.35` / `3.2h` | `2,344/2,344` | **`0.861 / 0.861 / 0.890`** (`EXC`) | **UNAN `ACCEPTABLE`** (`GOOD 5/5` / `acc`, **`0` FM**) | **WIN `1–0–1`** (`tie` / **`4–0–1`**) | `WAPE 0.103`; `0` FM both judges (`v0.4.2b` `MdonZLt`: `0.968` gated, **UNAN `GOOD` `5/5`**, `2–0` vs Bare). |
| **17. RSV Infant** | **`v3.2.2`** (`JQjBnKu`) | `$46.54` / `2.8h` | `PASS` | `0.709 / 0.549 / 0.707` | **UNAN `ACCEPTABLE`** (`GOOD 5/5` / `acc`, `0` FM) | `0–1–1` narrow (won `3–2` OAI axes) | `7/7` contradictions; beat prior UNAN `GOOD` `v0.4.2b` (`ribcsaT`) `1–0–1` in blinded H2H. |
| **18. Nigeria Malaria** | **`v3.2.3`** (`GAqBAKJ`) | `$49.92` / `3.6h` | `1,471/1,471` | **`0.808 / 0.726 / 0.822`** (`GOOD`) | **UNAN `ACCEPTABLE`** (`GOOD 5/5` / `acc`, **`0` FM**) | `0–2` vs Bare #1 draw (won `uq 2–0`) | `0` FM both judges; `WAPE 0.162`; **WIN `1–0–1`** vs `v3.2.1` (`0.895` det) & `v0.4.2b`. |

---

## 4. Evaluation Methodology & Metrics Legend

- **Deterministic Grading (`Raw / Gated / Living`):** Automated checks covering framing, empirical data retrieval, literature verification, clean-room offline reproduction (`model/reproduce.py`), structural invariants, calibration/holdout skill, counterfactual concordance, scalar traceability, and zero contamination.
- **2-Provider Reasoning Judge (`openai:gpt-6.2-sol` + `anthropic:claude-opus-5-5`):** Independent code + data + report audit across 5 axes (`data_forensics`, `model_structure`, `uncertainty_uq`, `code_vs_prose`, `policy_decision_utility`), assigning absolute tiers (`unacceptable`, `acceptable`, `good`, `excellent`) under a strict calibration-first standard.
- **Blinded Position-Swap-Debiased H2H:** Every pair is judged in both `(Alpha, Beta)` and `(Beta, Alpha)` orders by both providers; disagreements across swap orders are downgraded to `tie`.
- **Supplementary 3-Axis Brief Assessment (`scripts/assess_briefs.py`):** Offline deterministic rubric measuring Brief Clarity & Visual Communication, Holdout & Epistemic Discipline, and Decision-Space Cartography (`0` changes to core DMB 5-axis rubric).

### How to Add New Runs Over Time
1. Append a new entry to [`docs/benchmarks/results.json`](benchmarks/results.json) with verified deterministic, 2-provider judge, H2H, and supplementary brief scores.
2. Update the corresponding row in Section 1 / Section 2 of this file (`docs/BENCHMARKS.md`) and update `Last updated`.
3. Open a PR (zero-domain-literal CI checks apply strictly to `v3/`, `cowork-plugin/`, and `scripts/build_cowork_plugin.py`, never `docs/`).
