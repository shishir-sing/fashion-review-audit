# Why Fashion Buyers Give 1–2 Stars — and Can an LLM Be Trusted to Read the Reasons?

**Author:** Shishir Singh  
**Date:** December 2026  
**Data:** Amazon Reviews 2023 — Fashion (`Amazon_Fashion.jsonl.gz` + `meta_Amazon_Fashion.jsonl.gz`, McAuley Lab)  
**Model Audited:** `gemini-3.5-flash-lite` (structured JSON output, `temperature=0.0`)  
**Reporting Status:** **Exploratory / Unvalidated Tagger** (per `CRITERIA.md` fallback rule: blind human-vs-LLM $\kappa = 0.555$ is moderate, and pre-registered pass/fail bars plus the 30-review human intra-rater check were not finalized prior to evaluation)

---

## Executive Summary

1. **Product Finding (Exploratory, $n = 5,570$):** **Quality & Durability (40.6%)** and **Fit & Sizing (35.2%)** account for **75.7%** of 1–2★ Amazon Fashion reviews; adding **Not as Described (12.5%)** covers **88.2%**. This mix has barely budged in a decade (2014–2023) and does not differ meaningfully between verified and unverified purchases.
2. **AI Reliability Finding (Blind Validation, $n = 100$):** **Do not trust an LLM tagger based on self-consistency.** Two differently worded prompts on `gemini-3.5-flash-lite` agreed **93.0%** of the time ($\kappa = 0.896$) on the validation set—yet agreed with a blind human labeler only **68.0%** of the time ($\kappa = 0.555$, 95% Wilson CI `[58.3%, 76.3%]`, Macro-F1 `0.477`).
3. **Why Accuracy Hit 68% (32-Error Post-Hoc Audit):** The 32 misses were not mostly LLM hallucinations. A post-hoc audit showed a heavy mix of **uncalibrated single-human rubric drift** (e.g., labeling *"cheaply made"* as `price_value` and defects/smell as `other`, where the LLM followed `CRITERIA.md` more strictly), **multi-complaint single-label overlap**, and a smaller set of genuine LLM errors. The blind 68.0% score is kept locked without post-hoc edits.
4. **Operational Verdict:** Ship LLM review tagging only with **(a) dual-prompt disagreement routing** (when Prompt A $\neq$ Prompt B, accuracy plunges from **72.0%** to **14.3%**, $p = 0.0041$), **(b) a multi-label schema**, and **(c) a 2-rater calibrated gold set** before using tail-class shares for product decisions.

---

## 1. Study Design & Anti-Leakage Discipline

To avoid cherry-picking and post-hoc storytelling, taxonomy definitions (`CRITERIA.md`) and 7 DuckDB SQL queries (`analysis.sql`) were locked before running tagging or analysis. Reviews were split into strictly disjoint sets (`seed = 42`):

| Split | $n$ | Purpose |
| :--- | :---: | :--- |
| `discovery` | 300 | Blind LLM clustering to test whether Taxonomy v1 missed major themes |
| `dev` | 30 | Prompt engineering & boundary check (only split inspected before locking prompts) |
| `validation` | 100 | Strictly blind human labeling (`data/validation_blind.csv`); isolated from prevalence tables |
| `analysis` | 5,570 | Leak-free 1–2★ complaint analysis |
| `comparison_4_5` | 1,000 | 4–5★ baseline for review length, verified rate, and price coverage |

**Stage 2 Blind Discovery Check ($n = 300$):** Unsupervised clustering converged on the same core buckets as Taxonomy v1, with `other` at only **5.0% (15/300)**—justifying keeping Taxonomy v1 locked. Discovery also surfaced two structural insights:
* `quality_durability` splits into three distinct failure modes in Amazon Fashion: **breakage/wear (59)**, **cheap material/texture (47)**, and **functional/usability defects on accessories (39)** (e.g., sunglasses lenses, watches, clasps).
* The LLM silently dropped **5 of 300 IDs** in a single-shot prompt—prompting us to build an automatic catch-up verification loop in Stage 3 that guaranteed **100% ID coverage** across all 5,670 rows.

---

## 2. Can an LLM Be Trusted to Read the Reasons? (Stage 4 Audit)

![LLM Reliability Audit](results/charts/02_llm_reliability_audit.png)

### Key Validation Metrics (Blind $n = 100$)

| Comparison | Exact Agreement | 95% Wilson CI | Cohen's $\kappa$ |
| :--- | :---: | :---: | :---: |
| **Prompt A vs. Blind Human (Primary)** | **68.0% (68/100)** | `[58.3%, 76.3%]` | **0.555** |
| Prompt B vs. Blind Human (Sensitivity) | 71.0% (71/100) | `[61.5%, 79.0%]` | 0.598 |
| **Prompt A vs. Prompt B (Self-Consistency)** | **93.0% (93/100)** | — | **0.896** |
| Prompt A vs. B on `analysis` ($n = 5,570$) | 90.1% (5,019/5,570) | — | 0.857 |

*(Cohen's $\kappa = 0.555$ matched to 3 decimal places between `scikit-learn` and pure DuckDB SQL.)*

### Three Reliability Lessons for AI PMs

1. **The Self-Consistency Trap (+25.0 pp illusion):** Prompt A (rubric-based) and Prompt B (decision-tree root cause) agreed 93.0% of the time on validation, yet agreed with the human only 68.0% of the time. Two prompts on the same model share correlated biases; self-consistency measures *stability*, not *truth*.
2. **Disagreement Works for Triage, Not Full Coverage:**
   * When `theme_a == theme_b` ($n = 93$), Prompt A accuracy is **72.0%** (67/93, 95% CI `[62.2%, 80.1%]`).
   * When `theme_a != theme_b` ($n = 7$), Prompt A accuracy collapses to **14.3%** (1/7, 95% CI `[2.6%, 51.3%]`; Fisher's exact $p = 0.0041$).
   * **Trade-off:** Flagging disagreements catches errors with **85.7% precision (6/7)**, making it a high-signal human-review queue (~9.9% of volume on `analysis`, or 551/5,570 reviews). However, recall is only **18.8% (6/32)**—**81.2% of errors (26/32) happen silently when both prompts agree.**
3. **Class-Level Bias & Post-Hoc Error Audit (32 Misses):**
   * `fit_sizing` (F1 `0.800`) and `quality_durability` (F1 `0.747`) are the most usable classes, though `quality_durability` acts as a sink (+11 predicted vs. human: 47 vs. 36). `not_as_described` has high precision (`0.857`) but low recall (`0.522`), and `price_value` collapsed (`0/5` predicted).
   * **Root cause of the 32 misses:** Inspecting all 32 rows revealed three distinct sources:
     1. *Human rubric drift:* 4 of 5 human `price_value` tags were actually *"cheaply made"* / breakage complaints (`L00357`, `L00374`, `L00418`, `L00421`), and 5 of 9 human `other` tags were explicit defects or odor (`L00346`, `L00347`, `L00378`, `L00395`, `L00417`)—all of which `CRITERIA.md` assigns to `quality_durability`.
     2. *Multi-complaint ceiling:* Reviews citing 2–3 failures at once (e.g., `L00429`: *"Terrible fit and quality."*).
     3. *Genuine LLM misses:* Over-reading bare 1-word complaints (e.g., `L00427`: *"Awful"* tagged `not_as_described`) and missing listing-photo mismatches when sizing was also mentioned (`L00366`).

---

## 3. Why Fashion Buyers Give 1–2 Stars (Stage 5 — Exploratory / Unvalidated)

![Theme Distribution](results/charts/01_theme_distribution.png)

### Overall Complaint Mix (`analysis`, $n = 5,570$)

| Theme | Prompt A ($k$) | Share | 95% Wilson CI | Prompt B Share | B − A (pp) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `quality_durability` | 2,259 | **40.6%** | `[39.3%, 41.9%]` | 41.7% | +1.10 |
| `fit_sizing` | 1,959 | **35.2%** | `[33.9%, 36.4%]` | 32.8% | −2.42 |
| `not_as_described` | 696 | **12.5%** | `[11.7%, 13.4%]` | 14.2% | +1.71 |
| `delivery_packaging` | 378 | **6.8%** | `[6.2%, 7.5%]` | 7.2% | +0.45 |
| `other` | 194 | **3.5%** | `[3.0%, 4.0%]` | 2.8% | −0.66 |
| `price_value` | 84 | **1.5%** | `[1.2%, 1.9%]` | 1.3% | −0.16 |

*Validation caveat:* Raw shares likely slightly overstate `quality_durability` and understate `not_as_described`. Even accounting for that shift, `quality_durability` and `fit_sizing` remain the dominant drivers.

### Decade-Long Stability & Verified-Purchase Null Result

![Yearly Trends](results/charts/03_theme_trends_by_year.png)

* **No structural shift over 10 years (2014–2023, $n \ge 50$/yr, 5,521 reviews):** `quality_durability` remains in a tight **37.0%–43.5%** band and `fit_sizing` in **27.8%–39.6%** across the entire decade. `delivery_packaging` ticked up modestly from **5.3% (2021)** to **8.7%–8.8% (2022–2023)**.
* **Verified ($n = 5,176$) vs. Unverified ($n = 394$) — Clean Null Result:** Every theme's 95% Wilson CI overlaps (`fit_sizing`: 35.4% vs. 32.0%, $p = 0.17$; `delivery_packaging`: 6.7% vs. 8.6%, $p = 0.14$). Filtering out unverified reviews does not change the product roadmap.
* **1–2★ vs. 4–5★ Baseline ($n = 1,000$):** Unhappy buyers write **32.1% longer** reviews at the median (103 vs. 78 chars) and have nearly identical verified-purchase rates (92.9% vs. 93.5%).

### Exploratory Slices: Price Quartiles & Fast-Fashion Stores

![Exploratory Price and Stores](results/charts/04_exploratory_price_and_stores.png)

* **Price Quartiles (Exploratory, priced subset $n = 799$ / 14.3% coverage):** `fit_sizing` rises from **23.0%** in Q2 (`$10.95–$16.99`) to **36.2%** in Q4 (`$25.49–$988.80`; overall $\chi^2 = 8.76, p = 0.033$; Q4 vs. Q2 $p = 0.0044$). **Confounder:** Q4 likely skews toward structured apparel while Q1–Q2 include low-cost accessories, and 85.7% of `analysis` rows lack active 2023 prices.
* **Store-Level Concentration (Exploratory, stores with $n \ge 20$):** Fast-fashion apparel stores heavily over-index on `fit_sizing` compared to the 35.2% category average—led by **GRACE KARIN (77.3%, $n=22$)**, **SweatyRocks (63.6%, $n=22$)**, **SheIn (50.0%, $n=26$)**, **NELEUS (48.4%, $n=31$)**, **Romwe (48.1%, $n=27$)**, and **Floerns (47.8%, $n=23$)**.

---

## 4. Product & AI System Recommendations

### For Marketplace / Catalog Product Teams
1. **Prioritize fit tooling on high-fit-share apparel stores first:** Deploying garment-level measurement tables, verified-buyer fit sliders (*runs small / true to size / runs large*), and size-recommendation nudges on fast-fashion sellers (where fit drives 48%–77% of 1–2★ reviews) targets the highest-leverage preventable return driver.
2. **Separate "material/breakage" from "accessory function" in seller QA:** Stage 2 discovery showed quality failures aren't just fabric—broken clasps, watch batteries, and distorted lenses require accessory-specific defect tracking and supplier return-rate thresholds.

### For AI / Eval Engineering (Before Productionizing This Tagger)
1. **Calibrate human ground truth first:** Run a 30-review **intra-rater** and **2-rater inter-rater** calibration pass with explicit edge-case examples (*"cheaply made"* $\neq$ `price_value`) before tuning prompts.
2. **Switch to multi-label + primary theme:** Allow 1–2 secondary tags so multi-complaint reviews (*"terrible fit and quality"*) stop creating artificial accuracy ceilings.
3. **Route Prompt A $\neq$ B disagreements to human review:** Routing the ~9.9% disputed slice catches the highest-error bucket (85.7% error rate) at low cost, paired with a rolling 100-review monthly blind audit to catch silent drift.

---

## 5. Limitations & Honest Caveats

* **Metadata price missingness (85.7%):** Only 799 of 5,570 `analysis` rows (14.3%) and 189 of 1,000 `comparison_4_5` rows (18.9%) had non-null prices in `meta_Amazon_Fashion.jsonl.gz`. Price-quartile conclusions do not generalize to delisted/older SKUs.
* **ASCII language filter gap:** The Stage 1 `>20% non-ASCII` heuristic let plain-ASCII non-English reviews slip through (e.g., Spanish `L00361`). Production pipelines should use a dedicated language detector (`fasttext` / `langid`).
* **Unfinalized `CRITERIA.md` thresholds:** Pass/fail bars in `CRITERIA.md` lines 38–40 remained `[TBD]`; accordingly, all Stage 5 results are strictly reported as **exploratory / unvalidated**.