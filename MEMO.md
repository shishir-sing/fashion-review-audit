# Why Fashion Buyers Give 1–2 Stars — and Can an LLM Be Trusted to Read the Reasons?

**Author:** Shishir Singh  
**Date:** December 2026  
**Data:** Amazon Reviews 2023 — Fashion (`Amazon_Fashion.jsonl.gz` + `meta_Amazon_Fashion.jsonl.gz`, McAuley Lab; Hou et al., 2024, arXiv:2403.03952)  
**Model Audited:** `gemini-3.5-flash-lite` (structured JSON output, `temperature=0.0`)  
**Reporting Status:** **Exploratory / Unvalidated Tagger** (Taxonomy v1 and the 7 SQL queries were locked before execution, but the three pass/fail thresholds in `CRITERIA.md` were never filled in and the 30-review human intra-rater check was not run; per the fallback rule, all downstream results are exploratory)

---

## Executive Summary

1. **Product Finding (Exploratory, $n = 5,570$):** Fit & Sizing and Quality & Durability are the two largest themes (fit roughly 28% to 35%, quality roughly 32% to 41% depending on how misclassification is handled); their order is uncertain. Not as Described is likely understated by raw counts (12.5% raw, about 23% adjusted). Across 2014–2023 there is **no detectable shift** in the yearly mix, and verified vs. unverified purchases show overlapping intervals (though with only 394 unverified reviews, differences of several percentage points cannot be ruled out).
2. **AI Reliability Finding (Blind Validation, $n = 100$):** **Do not trust an LLM tagger based on self-consistency.** Two differently worded prompts on `gemini-3.5-flash-lite` agreed **93.0%** of the time ($\kappa = 0.896$) on the validation set—yet agreed with a blind single-human labeler only **68.0%** of the time ($\kappa = 0.555$, 95% Wilson CI `[58.3%, 76.3%]`, Macro-F1 `0.477`).
3. **Why Accuracy Hit 68% (32-Error Post-Hoc Audit):** The 68.0% headline partly measures human rubric noise. A post-hoc audit found that **9 of the 32 misses** came from my own blind labels disagreeing with `CRITERIA.md` (4 of 5 `price_value` labels and 5 of 9 `other` labels where the model predicted `quality_durability`). Under post-hoc single-adjudicator correction, accuracy would be ~77% (kept out of the headline because it is post-hoc), narrowing the self-consistency gap from **+25 pp** to **~16 pp**. The core lesson still holds, but the gap is softer than the raw headline implies.
4. **Operational Verdict:** Before using LLM review tagging for product decisions, **(a) add a second blind human labeler** to measure human-vs-human $\kappa$, **(b) switch to a multi-label schema**, and **(c) route dual-prompt disagreements to human review** (when Prompt A $\neq$ Prompt B, accuracy drops from **72.0%** to **14.3%**, $p = 0.0041$).

---

## 1. Study Design & Anti-Leakage Discipline

Taxonomy definitions (`CRITERIA.md`) and 7 DuckDB SQL queries (`analysis.sql`) were locked before running tagging or analysis. However, the three numeric pass/fail thresholds in `CRITERIA.md` remained `[TBD]` and the 30-review intra-rater re-label was not run, so all downstream theme shares are reported as **exploratory / unvalidated**. Reviews were split into strictly disjoint sets (`seed = 42`):

| Split | $n$ | Purpose |
| :--- | :---: | :--- |
| `discovery` | 300 | Blind LLM clustering to test whether Taxonomy v1 missed major themes |
| `dev` | 30 | Prompt engineering & boundary check (only split inspected before locking prompts) |
| `validation` | 100 | Strictly blind human labeling (reproducible IDs + labels in `results/validation_labels.csv`, no review text) |
| `analysis` | 5,570 | Leak-free 1–2★ complaint analysis |
| `comparison_4_5` | 1,000 | 4–5★ baseline for review length, verified rate, and price coverage |

**Stage 2 Blind Discovery Check ($n = 300$):** Unsupervised clustering converged on the same core buckets as Taxonomy v1, with `other` at **5.0% (15/300)**—supporting keeping Taxonomy v1 locked. Discovery also showed:
* `quality_durability` splits into three distinct failure modes in Amazon Fashion: **breakage/wear (59)**, **cheap material/texture (47)**, and **functional/usability defects on accessories (39)** (e.g., sunglasses lenses, watches, clasps).
* In a single-shot prompt, the LLM emitted 295 assignments across **294 unique IDs** (duplicating `L00180` across two groups and omitting 6 unique IDs)—prompting an automatic catch-up verification loop in Stage 3 that guaranteed **100% ID coverage** across all 5,670 rows.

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

*(Cohen's $\kappa = 0.555$ matched to 3 decimal places between `scikit-learn` and pure DuckDB SQL. Full reproducible labels without review text are in `results/validation_labels.csv`.)*

### Three Reliability Lessons for AI PMs

1. **The Self-Consistency Trap (Raw +25.0 pp; ~16 pp Post-Hoc):** Prompt A (rubric-based) and Prompt B (decision-tree root cause) agreed 93.0% of the time on validation, versus 68.0% raw agreement with the blind human (~77% if the 9 human-rubric-drift cases are adjudicated post-hoc). Even after accounting for human drift, self-consistency overstates ground-truth alignment because two prompts on the same model share correlated biases.
2. **Disagreement Works for Triage, Not Full Coverage:**
   * When `theme_a == theme_b` ($n = 93$), Prompt A accuracy is **72.0%** (67/93, 95% CI `[62.2%, 80.1%]`).
   * When `theme_a != theme_b` ($n = 7$), Prompt A accuracy collapses to **14.3%** (1/7, 95% CI `[2.6%, 51.3%]`; Fisher's exact $p = 0.0041$).
   * **Trade-off:** Flagging disagreements catches errors with **85.7% precision (6/7)** (~9.9% of `analysis` volume, or 551/5,570 reviews), but recall is only **18.8% (6/32)**—**81.2% of errors (26/32) occur silently when both prompts agree.**
3. **Class-Level Bias & Post-Hoc Error Audit (32 Misses):**
   * `fit_sizing` (F1 `0.800`) and `quality_durability` (F1 `0.747`) are the most usable classes, though `quality_durability` absorbs other themes (+11 predicted vs. human: 47 vs. 36). `not_as_described` has high precision (`0.857`) but low recall (`0.522`), and `price_value` collapsed (`0/5` predicted).
   * **Root cause of the 32 misses:**
     1. *Human rubric drift (9 cases):* 4 of 5 human `price_value` tags were *"cheaply made"* / breakage complaints (`L00357`, `L00374`, `L00418`, `L00421`), and 5 of 9 human `other` tags were explicit defects or odor (`L00346`, `L00347`, `L00378`, `L00395`, `L00417`)—all assigned to `quality_durability` by both `CRITERIA.md` and the LLM.
     2. *Multi-complaint ceiling:* Reviews citing 2–3 failures at once (e.g., `L00429`: *"Terrible fit and quality."*).
     3. *Genuine LLM misses:* Over-reading bare 1-word complaints (e.g., `L00427`) and missing listing-photo mismatches when sizing was also mentioned (`L00366`).

---

## 3. Why Fashion Buyers Give 1–2 Stars (Stage 5 — Exploratory / Unvalidated)

![Theme Distribution](results/charts/01_theme_distribution.png)

### Overall Complaint Mix & Misclassification-Adjusted Plausible Ranges (`analysis`, $n = 5,570$)

Raw tagger counts inherit the validation confusion matrix. The right-hand columns propagate `results/stage4_confusion_matrix.csv` via 20,000 nonparametric bootstrap resamples of the $n = 100$ validation set (`results/stage5_adjusted_three_way.csv`):

| Theme | Raw (%) | As-Labeled Adjusted [95% Range] | Post-Hoc Adjudicated, Single Adjudicator [95% Range] | Evidence Note |
| :--- | :---: | :---: | :---: | :--- |
| `quality_durability` | 40.6% | 32.3% [25.1%, 39.8%] | 40.1% [33.9%, 46.6%] | |
| `fit_sizing` | 35.2% | 28.4% [22.0%, 34.7%] | 28.4% [21.9%, 34.6%] | |
| `not_as_described` | 12.5% | 22.6% [15.9%, 29.4%] | 22.6% [16.0%, 29.4%] | |
| `delivery_packaging` | 6.8% | 2.3% [0.0%, 5.4%] | 2.3% [0.0%, 5.4%] | thin evidence (6 predictions) |
| `other` | 3.5% | 8.7% [3.6%, 14.8%] | 4.4% [0.8%, 9.2%] | thin evidence (3 predictions) |
| `price_value` | 1.5% | 5.8% [2.4%, 9.8%] | 2.4% [1.5%, 4.3%] | thin evidence (0 predictions); 0 predictions: diagonal fallback = 1 |

Ranges propagate tagger error from a 100-review validation set. Delivery, price and other rest on 6, 0 and 3 predictions, so treat them as sensitivity checks, not estimates. For price_value the method assumes a never-predicted class was predicted correctly.

*Note:* The as-labeled adjusted ranges reflect the locked blind human labels (including the 9 rubric-drift cases), so they represent an upper bound on how much misclassification shifts raw shares—most notably showing that `not_as_described` is likely understated by raw Prompt A counts.

### Yearly Mix & Verified-Purchase Cut

![Yearly Trends](results/charts/03_theme_trends_by_year.png)

* **No detectable shift across 2014–2023 ($n$ between 91 and 902/yr, 5,521 reviews):** `quality_durability` stays within **37.0%–43.5%** and `fit_sizing` within **27.8%–39.6%**. Given annual sample sizes, modest year-to-year shifts cannot be ruled out.
* **Verified ($n = 5,176$) vs. Unverified ($n = 394$):** Every theme's 95% Wilson CI overlaps (`fit_sizing`: 35.4% vs. 32.0%, $p = 0.17$; `delivery_packaging`: 6.7% vs. 8.6%, $p = 0.14$). Because only 394 unverified reviews appear in the analysis split, differences of several percentage points cannot be ruled out.
* **1–2★ vs. 4–5★ Baseline ($n = 1,000$):** 1–2★ reviews are **32.1% longer** at the median (103 vs. 78 chars) with similar verified-purchase rates (92.9% vs. 93.5%).

### Exploratory Leads to Check: Price Quartiles & Store-Level Fit Shares

![Exploratory Price and Stores](results/charts/04_exploratory_price_and_stores.png)

* **Price Quartiles (Exploratory, priced subset $n = 799$ / 14.3% coverage):** `fit_sizing` is associated with higher share in Q4 (`$25.49–$988.80`, **36.2%**) than Q2 (`$10.95–$16.99`, **23.0%**; overall $\chi^2 = 8.76, p = 0.033$). **Confounder:** Q4 likely mixes structured apparel with Q1–Q2 accessories, and 85.7% of analysis rows lack active 2023 prices.
* **Store-Level Fit Concentration (Post-Hoc Lead Only, `results/stage5_store_ci.csv`):** Because these 7 stores were selected post-hoc with small samples (`n = 22–31`, 6 of 7 have `n < 30`), wide intervals apply—this is a **lead to check on a larger sample**, not a store-targeting recommendation:
  * **GRACE KARIN:** 17/22 (**77.3%**, 95% CI `[56.6%, 89.9%]`, *n < 30*)
  * **SweatyRocks:** 14/22 (**63.6%**, 95% CI `[43.0%, 80.3%]`, *n < 30*)
  * **SheIn:** 13/26 (**50.0%**, 95% CI `[32.1%, 67.9%]`, *n < 30*)
  * **NELEUS:** 15/31 (**48.4%**, 95% CI `[32.0%, 65.2%]`)
  * **Romwe:** 13/27 (**48.1%**, 95% CI `[30.7%, 66.0%]`, *n < 30*)
  * **Floerns:** 11/23 (**47.8%**, 95% CI `[29.2%, 67.0%]`, *n < 30*)
  * **Verdusa:** 10/26 (**38.5%**, 95% CI `[22.4%, 57.5%]`, *n < 30*)

---

## 4. Product & AI System Recommendations

### For Marketplace / Catalog Product Teams
1. **Focus product discovery on `fit_sizing` and `not_as_described` as top addressable complaint drivers:** Reviews do not measure return rates directly, so pair these complaint themes with internal return-reason logs before sizing ROI. Garment-level measurement tables, verified-buyer fit sliders (*runs small / true to size / runs large*), and stricter listing-photo / fabric-content checks target the highest-volume addressable complaint drivers.
2. **Separate "material/breakage" from "accessory function" in seller QA:** Stage 2 discovery showed quality complaints span both fabric/stitching and accessory function (clasps, watch batteries, lenses), which require different QA checks.

### For AI / Eval Engineering (Before Productionizing This Tagger)
1. **Add a second blind human labeler first:** Have a second rater label the same 100 reviews blind to measure **human-vs-human $\kappa$** alongside a 30-review intra-rater check. If human-vs-human $\kappa$ sits near ~0.6, the tagger is already near the human noise ceiling—making schema redesign more valuable than prompt tuning.
2. **Switch to multi-label + primary theme:** Allow 1–2 secondary tags so multi-complaint reviews stop creating artificial accuracy ceilings.
3. **Route Prompt A $\neq$ B disagreements to human review:** Routing the ~9.9% disputed slice catches the highest-error bucket (85.7% error rate) at low cost, paired with a rolling 100-review monthly blind audit to catch silent drift.

---

## 5. Limitations & Honest Caveats

* **No second human labeler & unfinalized validity bar:** `CRITERIA.md` pass/fail thresholds remained `[TBD]`, the 30-review intra-rater check was not run, and only one human labeled the 100-review blind set (so human-vs-human $\kappa$ is unknown).
* **Reviews are not returns:** Star-rating complaints measure expressed dissatisfaction among reviewers, not overall return rates or revenue impact.
* **Metadata price missingness (85.7%):** Only 799 of 5,570 `analysis` rows (14.3%) and 189 of 1,000 `comparison_4_5` rows (18.9%) had non-null prices in `meta_Amazon_Fashion.jsonl.gz`.
* **ASCII language filter gap:** The Stage 1 `>20% non-ASCII` heuristic let plain-ASCII non-English reviews slip through (e.g., Spanish `L00361`). Production pipelines should use a dedicated language detector (`fasttext` / `langid`).