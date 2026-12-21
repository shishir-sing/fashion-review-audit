# Amazon Fashion 1–2★ Review Theme Audit

**Core Question:** *Why do Amazon Fashion buyers leave 1–2 star reviews, and can a low-cost LLM be trusted to classify complaint themes at scale?*

Read the full executive write-up in **[`MEMO.md`](MEMO.md)** and the methodology adjustments log in **[`DEVIATIONS.md`](DEVIATIONS.md)**.

> **Methodology status:** Taxonomy v1 and all 7 DuckDB SQL queries were locked before execution (`CRITERIA.md`, `analysis.sql`). Because numeric pass/fail thresholds in `CRITERIA.md` were left as `[TBD]`, no binary pass/fail verdict is issued and all downstream Stage 5 theme shares are reported as **exploratory / unvalidated**.

---

## Key Findings (Exploratory, $n = 5,570$ Analysis Split)

- Fit & Sizing and Quality & Durability are the two largest themes (fit roughly 28% to 35%, quality roughly 32% to 41% depending on how misclassification is handled); their order is uncertain. Not as Described is likely understated by raw counts (12.5% raw, about 23% adjusted).
- **Blind Validation ($n = 100$):** Prompt A achieved **68.0% accuracy** (Cohen's $\kappa = 0.555$) and Prompt B achieved **71.0% accuracy** (Cohen's $\kappa = 0.598$) against blind human labels. All 100 text-free labels are archived in [`results/validation_labels.csv`](results/validation_labels.csv) and verified cell-for-cell against `results/stage4_confusion_matrix.csv`.

---

## Overall Complaint Breakdown (Three-Way Sensitivity)

| Theme | Raw (%) | As-Labeled Adjusted [95% Range] | Post-Hoc Adjudicated, Single Adjudicator [95% Range] | Evidence Note |
| :--- | :---: | :---: | :---: | :--- |
| `quality_durability` | 40.6% | 32.3% [25.1%, 39.8%] | 40.1% [33.9%, 46.6%] | |
| `fit_sizing` | 35.2% | 28.4% [22.0%, 34.7%] | 28.4% [21.9%, 34.6%] | |
| `not_as_described` | 12.5% | 22.6% [15.9%, 29.4%] | 22.6% [16.0%, 29.4%] | |
| `delivery_packaging` | 6.8% | 2.3% [0.0%, 5.4%] | 2.3% [0.0%, 5.4%] | thin evidence (6 predictions) |
| `other` | 3.5% | 8.7% [3.6%, 14.8%] | 4.4% [0.8%, 9.2%] | thin evidence (3 predictions) |
| `price_value` | 1.5% | 5.8% [2.4%, 9.8%] | 2.4% [1.5%, 4.3%] | thin evidence (0 predictions); 0 predictions: diagonal fallback = 1 |

Ranges propagate tagger error from a 100-review validation set. Delivery, price and other rest on 6, 0 and 3 predictions, so treat them as sensitivity checks, not estimates. For price_value the method assumes a never-predicted class was predicted correctly.

*Note: The post-hoc adjudicated (single adjudicator) sensitivity check reflects 9 of 32 validation disagreements where the initial blind label drifted from `CRITERIA.md` definitions (`0.77` post-hoc accuracy vs. `0.68` locked blind accuracy). It is never used in headlines or pass/fail verdicts.*

---

## Repository Map

| File | Description |
| :--- | :--- |
| [`MEMO.md`](MEMO.md) | Executive case study with full findings, error analysis, and product recommendations |
| [`CRITERIA.md`](CRITERIA.md) | Pre-registered taxonomy v1 and evaluation plan (unedited since Stage 0 commit) |
| [`DEVIATIONS.md`](DEVIATIONS.md) | Log of methodology adjustments and departures from the pre-registered plan |
| [`analysis.sql`](analysis.sql) | 7 DuckDB SQL queries locked prior to execution (Wilson 95% CIs, Cohen's $\kappa$, trends) |
| `stage1_sample.py` – `stage4_validate.py` | Sampling, tagging, and blind validation pipeline scripts |
| `stage5c_labels_and_sensitivity.py` | Fail-closed label export (`results/validation_labels.csv`) and 3-way bootstrap sensitivity table (`results/stage5_adjusted_three_way.csv`) |
| `results/validation_labels.csv` | Text-free blind validation labels (`review_id`, `human_theme`, `theme_a`, `theme_b`; 100 rows) |
| `results/stage5_adjusted_three_way.csv` | Exported three-way theme share sensitivity table ($B = 20{,}000$, seed `42`) |

---

## Data & Privacy Note

Raw Amazon review text under `data/` is excluded via `.gitignore` and never committed to this repository. All files in `results/` contain only aggregated counts, metrics, or `review_id`-level theme tags without review text.