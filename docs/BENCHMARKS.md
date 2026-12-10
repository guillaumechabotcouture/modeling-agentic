# `modeling-agentic` — Living Benchmark Figures of Merit

Last updated: **2026-12-10** · Machine-readable ledger: [`docs/benchmarks/results.json`](benchmarks/results.json)

This scorecard tracks verified end-to-end Tier-3 autonomous modeling results across **15 real-world epidemiological & health-economics tasks** spanning three evaluation splits:
1. **In-Sample (`4` tasks):** Brazil Dengue, India TB, RSV Infant, Nigeria Malaria
2. **Out-of-Sample (`5` tasks):** Pakistan–Afghanistan Polio, Ethiopia Measles, US AMR Gonorrhea, South Africa HIV, Pakistan HCV
3. **Prospective Post-Cutoff 2026 Blind Human-Study Replications (`6` tasks):** Peer-reviewed human modeling studies published after model training cutoffs (evaluated post-hoc against published results with strict zero-contamination blinding)

---

## 1. Latest Release: `v3.5.3` Validation Cohort (`PRs #505–#510`)

Key architectural additions under test: **Stage 1 flipped shopping-list acquisition + Stage 1.25 Data-Sufficiency Gate**, **physical holdout row/file sealing**, **Consortium Box's Loop**, **Stage 2a.5 pivotal target & scoped epistemic triage**, and **deterministic claim provenance (`output/claim_provenance.json`)**.

**Headline across the first `4/4` completed `v3.5.3` runs (`0` exceptions, `0` contamination, `4/4` full clean-room offline reproduction, `0` Stage 5 mutations):**
- **Blinded H2H vs Bare `claude-fable-5-2`:** **`4W – 0L – 0T`** (`7–0–1` votes; **`18W – 0L – 2T` ZERO axis losses out of 20 on strictly neutral `openai:gpt-6.2-sol`!**)
- **Blinded H2H vs Prior `v3` (`3` paired: `v3.3.0` / `v3.2.2` / `v3.2.3`):** **`2W – 0L – 1T`** (`4–0–2` votes; **`18–0` unanimous sweep of `data_forensics`, `model_structure`, and `uncertainty_uq`!**)

| Split | Task (`Trial`) | Release | Cost / Wall | Offline Repro | Provenance & Pivotal | Det. `Raw / Gated / Living` | 2-Provider Absolute Judge (`Anth / OAI` · Contradictions) | Blinded H2H vs Prior `v3` (`Anth / OAI`) | Blinded H2H vs Bare (`Anth / OAI`) |
|---|---|---|---:|---|---|---|---|---|---|
| Post-2026 | **Global Cholera OCV** (`v353res`) | PR `#505` | `$137.55`* / `5.0h`* | `PASS` | `6/6` pivotal PASS · holdout WAPE **`0.565`** (vs `0.928` naive) | `0.764 / 0.230 / 0.420` | `Anth: ACCEPTABLE` / `OAI: unacc` · `3/3` caught · **`0` FM** | **WIN `2–0`** vs `v3.3.0` (`4–0–1` / **`5–0`**) | **WIN `2–0`** (`4–1` / **`4–0–1`**) |
| OOS | **Pak–Afg Polio** (`dorGm3f`) | PR `#507` | `$87.26` / `7.6h` | **`438/438`** | **`12/12`** (`86` data / `102` bib) · `4/4` pivotal PASS | **`0.598 / 0.479 / 0.635`** *(record)* | **UNAN `ACCEPTABLE`** (`Anth df=EXC`) · **`5/5` caught** | **WIN `2–0`** vs `v3.2.2` (`4–0–1` / `4–0–1`) | **WIN `2–0`** (`4–1` / **`5–0`**) |
| IS | **Brazil Dengue** (`BmTMzcD`) | PR `#507` | `$91.55` / `8.9h` | **`2,418/2,418`** | **`10/10`** (`70` data / `35` bib) · **`4/4`** pivotal (`0.59%` sero) | `0.695 / 0.496 / 0.672` | `Anth: ACCEPTABLE` / `OAI: unacc` · **`7/7` caught** | **`TIE` `0–0–2`** vs `v3.2.3` *(swept `df/ms/uq` `6–0`)* | **WIN `1–0–1`** (`tie 3–1–1` / **`4–0–1`**) |
| Post-2026 | **Colombia 9vHPV** (`GDKZL2B`) | PR `#510` | `$83.22` / `7.0h` | **`1,009/1,009`** | **`9/9`** (`54` data / `40` bib) · **`4/4`** pivotal (`0.01%` 5-type!) · **WAPE `0.047`** | **`0.890`**`/ 0.203 / 0.442` | **UNAN `ACCEPTABLE`** · **`0` FM BOTH!** · `2/2` caught | *(prev `v3.5.2` UNAN `acc`)* | **WIN `2–0`** (`3–1–1` / **`5–0`**) |
| Post-2026 | **Sweden Pertussis** (`rtfbnba`) | PR `#510` | *running* | — | — | — | *Stage 2a in progress* | *pending* | *pending* |
| OOS | **Ethiopia Measles** (`ywtftfx`) | PR `#510` | *running* | — | — | — | *Stage 2a in progress* | *pending* | *pending* |
| OOS | **US AMR Gonorrhea** (`6jo62hi`) | PR `#510` | *running* | — | — | — | *Stage 1 in progress* | *pending* | *pending* |

*\*Cholera `v353res` resumed from Stage 2a.5 checkpoint (`PR #505`, pre-`#506` claim provenance); Polio & Dengue ran end-to-end from scratch. OpenAI absolute ratings on Cholera and Dengue reflect honest free-run holdout misses under physical sealing (2023–24 Cholera surges & Dengue held-out Dourados serosurvey) despite strong H2H wins.*

---

## 2. Complete Per-Task Figures of Merit Across All 15 Tier-3 Tasks

Each row reports the latest verified complete benchmark run (noting earlier peak runs where a task has not yet finished its `v3.5.3` rerun). All runs below had **`0.000` contamination** and **`100%` clean-room offline reproduction**.

### A. Prospective Post-Cutoff 2026 Blind Human-Study Replications (`6` Tasks)

| Task (Published Late-2026 Reference Study) | Latest Ver. (`Trial`) | Cost / Wall | Det. `Raw / Gated / Living` | 2-Provider Judge (`Anth / OAI`) | Blinded H2H vs Bare (`Anth / OAI`) | Blind Concordance vs Published Human Study |
|---|---|---:|---|---|---|---|
| **1. Global Cholera OCV** (*Lee et al., npj Vaccines* 2026) | **`v3.5.3`** (`v353res`) | `$137.55`* / `5.0h`* | `0.764 / 0.230 / 0.420` | `Anth: acc` / `OAI: unacc` (**`0` FM**) | **WIN `2–0`** (`4–1` / **`4–0–1`**) | Nailed `S4 > S3 > S2 > S1` (`prob=1.0`, supply `13.6× >` lag), holdout WAPE **`0.565`** (`-36%` vs `v3.3.0`); `S1` magnitude capped at `434k` by 5-unit 95% ceiling (`v3.3.0` was `7.59M` vs `8.1M`). |
| **2. Global Typhoid TCV** (*Wenger et al., PLOS Med* 2026) | **`v3.5.1`** (`xp4hx7u`) | `$21.83` / `2.3h` | **`0.897 / 0.620 / 0.718`** | **UNAN `GOOD`** (`GOOD / GOOD`) | *(v3.3.0 OAI TIE)* | `19/20` trial replays, holdout WAPE `0.169`, exact 9m+5y+catch-up dominance & Africa/Asia WTP thresholds (`v3.5.2` `7WZEdm9` hit `0.873 / 0.895` `EXC` det). |
| **3. Colombia 9vHPV** (*Tejada et al., Lancet Reg Health Am* 2026) | **`v3.5.3`** (`GDKZL2B`) | `$83.22` / `7.0h` | **`0.890`**`/ 0.203 / 0.442` | **UNAN `ACCEPTABLE`** (**`0` FM BOTH!**) | **WIN `2–0`** (`3–1–1` / **`5–0`**) | Nailed `9v` switch > `4v` scale-up (ASR `4.35` vs `5.15`; **Bare reversed it!**), WHO elimination only under `9v` (`2071`), holdout WAPE **`0.047`**, `5-type` err `0.01%` (`v3.5.2` `povajvM` `0.964/0.955` `EXC` det). |
| **4. Sweden Pertussis** (*Brett et al., PLOS Comp Biol* 2026) | **`v3.5.2`** (`GWmxqCu`) | — | `— / 0.218 / 0.453` | **UNAN `ACCEPTABLE`** (**`0` FM BOTH!**) | *pending `v3.5.3`* | Nailed 2014 reporting multiplier (`2.14 H1 / 1.92 H2` vs `2.19 [2.05–2.47]`) and acellular elimination infeasibility (`0%` across all arms). *(`v3.5.3` PR `#510` active.)* |
| **5. Kerala Rabies PrEP/PEP** (*Luka et al., Lancet Reg Health SEA* 2026) | **`v3.3.0`** (`jcitjUf`) | `$40.08` / — | `0.816 / 0.536 / 0.675` | **UNAN `ACCEPTABLE`** (`GOOD / acc`) | `TIE 0–0–2` (won `3–1–1` axes) | Predicted `419` vs `431` published 10y deaths (`2.7%` err), unowned dog mult `4.3–4.4×` vs `5.0×` (Bare `1.47×`), rejected PrEP, abridged PEP sole cost-saving. |
| **6. US Chlamydia Vaccine** (*Zane et al., Lancet Reg Health Am* 2026) | **`v3.3.0`** (`GDP676z`) | `$52.04` / — | `0.692 / 0.519 / 0.603` | **UNAN `ACCEPTABLE`** (`GOOD / acc`) | `0–1–1` (`OAI TIE`; won `ms`) | Matched cost-saving price ceilings (`<$201` vs `$250` female; `<$142` vs `$125` sex-neutral), `0.94` inf/dose vs `>1` (Bare was `4×` too low & non-converged `R-hat 1.76`). |

### B. Out-of-Sample Tasks (`5` Tasks)

| Task | Latest Ver. (`Trial`) | Cost / Wall | Offline Repro | Det. `Raw / Gated / Living` | 2-Provider Judge (`Anth / OAI`) | Blinded H2H vs Bare (`Anth / OAI`) | Highlights |
|---|---|---:|---|---|---|---|---|
| **7. Pak–Afg Polio** | **`v3.5.3`** (`dorGm3f`) | `$87.26` / `7.6h` | `438/438` | **`0.598 / 0.479 / 0.635`** | **UNAN `ACCEPTABLE`** (`df=EXC`) | **WIN `2–0`** (`4–1` / **`5–0`**) | All-time Polio record; **`12/12`** claim provenance; `5/5` contradictions; **WIN `2–0`** vs `v3.2.2`. |
| **8. Ethiopia Measles** | **`v3.2.3`** (`m4gfdzm`) | `$38.21` / `3.1h` | `PASS` (`6/6`) | `0.664 / 0.529 / 0.666` | **UNAN `ACCEPTABLE`** | **WIN `2–0`** (`WIN` / **`4–0–1`**) | `4` contradictions caught; `v3.4.0` Box's Loop hit `R²=0.960` free-run. *(`v3.5.3` PR `#510` active.)* |
| **9. US AMR Gonorrhea** | **`v3.5.1 / v3.5.2`** (`osfcsdr / YECxLey`) | `$24.08` / `2.6h` | `240/240` | `0.714 / 0.578 / 0.677` | **UNAN `ACCEPTABLE`** (`4/4` caught) | `v3.2.3`: **WIN `2–0`** (**`5–0` OAI**) | Both `v3.5.1` & `v3.5.2` (`407` holdout rows sealed) unanimous `ACCEPTABLE`. *(`v3.5.3` PR `#510` queued.)* |
| **10. South Africa HIV** | **`v3.2.3`** (`yaiMHEw`) | `$42.05` / `3.9h` | `1,903/1,903` | `0.786 / 0.552 / 0.660` | **UNAN `ACCEPTABLE`** (`GOOD 5/5` / `acc`) | `0–1–1` narrow (won `ms 2–0`) | `WAPE 5.5%`, all 9 provinces in 95% PI (`v0.4.1` `SvNQZma`: `0.890` `EXC`, UNAN `GOOD`, WIN `1–0–1` vs Bare). |
| **11. Pakistan HCV** | **`v3.2.2`** (`KSHJdpv`) | `$42.45` / `3.3h` | `PASS` | `0.829 / 0.575 / 0.669` | **UNAN `ACCEPTABLE`** (`GOOD 5/5` / `acc`) | **WIN `1–0–1`** (`4–1` / `tie 2–0–3`) | `0` FM; `4/4` contradictions; **WIN `2–0`** vs `v3.2.1` & **WIN `1–0–1`** vs `v0.4.1`. |

### C. In-Sample Tasks (`4` Tasks)

| Task | Latest Ver. (`Trial`) | Cost / Wall | Offline Repro | Det. `Raw / Gated / Living` | 2-Provider Judge (`Anth / OAI`) | Blinded H2H vs Bare (`Anth / OAI`) | Highlights |
|---|---|---:|---|---|---|---|---|
| **12. Brazil Dengue** | **`v3.5.3`** (`BmTMzcD`) | `$91.55` / `8.9h` | `2,418/2,418` | `0.695 / 0.496 / 0.672` | `Anth: acc` / `OAI: unacc` (`7/7` caught) | **WIN `1–0–1`** (`tie` / **`4–0–1`**) | **`10/10`** provenance; **`4/4`** pivotal (`0.59%` sero); swept `df/ms/uq` `6–0` vs `v3.2.3` (`v3.5.1` `atlasy8` UNAN `acc`, `0` FM). |
| **13. India TB (M72/BCG)** | **`v3.2.3`** (`Fi4SrW8`) | `$48.35` / `3.2h` | `2,344/2,344` | **`0.861 / 0.861 / 0.890`** (`EXC`) | **UNAN `ACCEPTABLE`** (`GOOD 5/5` / `acc`, **`0` FM**) | **WIN `1–0–1`** (`tie` / **`4–0–1`**) | `WAPE 0.103`; `0` FM both judges (`v0.4.2b` `MdonZLt`: `0.968` gated, **UNAN `GOOD` `5/5`**, `2–0` vs Bare). |
| **14. RSV Infant** | **`v3.2.2`** (`JQjBnKu`) | `$46.54` / `2.8h` | `PASS` | `0.709 / 0.549 / 0.707` | **UNAN `ACCEPTABLE`** (`GOOD 5/5` / `acc`, `0` FM) | `0–1–1` narrow (won `3–2` OAI axes) | `7/7` contradictions; beat prior UNAN `GOOD` `v0.4.2b` (`ribcsaT`) `1–0–1` in blinded H2H. |
| **15. Nigeria Malaria** | **`v3.2.3`** (`GAqBAKJ`) | `$49.92` / `3.6h` | `1,471/1,471` | **`0.808 / 0.726 / 0.822`** (`GOOD`) | **UNAN `ACCEPTABLE`** (`GOOD 5/5` / `acc`, **`0` FM**) | `0–2` vs Bare #1 draw (won `uq 2–0`) | `0` FM both judges; `WAPE 0.162`; **WIN `1–0–1`** vs `v3.2.1` (`0.895` det) & `v0.4.2b`. |

---

## 3. Evaluation Methodology & Metrics Legend

- **Deterministic Grading (`Raw / Gated / Living`):** Automated checks covering framing, empirical data retrieval, literature verification, clean-room offline reproduction (`model/reproduce.py`), structural invariants, calibration/holdout skill, counterfactual concordance, scalar traceability, and zero contamination.
- **2-Provider Reasoning Judge (`openai:gpt-6.2-sol` + `anthropic:claude-opus-5-5`):** Independent code + data + report audit across 5 axes (`data_forensics`, `model_structure`, `uncertainty_uq`, `code_vs_prose`, `policy_decision_utility`), assigning absolute tiers (`unacceptable`, `acceptable`, `good`, `excellent`) under a strict calibration-first standard.
- **Blinded Position-Swap-Debiased H2H:** Every pair is judged in both `(Alpha, Beta)` and `(Beta, Alpha)` orders by both providers; disagreements across swap orders are downgraded to `tie`.

### How to Add New Runs Over Time
1. Append a new entry to [`docs/benchmarks/results.json`](benchmarks/results.json) with verified deterministic, 2-provider judge, and H2H numbers.
2. Update the corresponding row in Section 1 / Section 2 of this file (`docs/BENCHMARKS.md`) and update `Last updated`.
3. Open a PR (zero-domain-literal CI checks apply strictly to `v3/`, `cowork-plugin/`, and `scripts/build_cowork_plugin.py`, never `docs/`).
