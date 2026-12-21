# Amazon Fashion 1–2★ Review Audit & LLM Reliability Eval

**Core Question:** *Why do Amazon Fashion buyers leave 1–2 star reviews, and can a low-cost LLM (`gemini-3.5-flash-lite`) be trusted to classify the reasons at scale?*

Read the full executive write-up in **[`MEMO.md`](MEMO.md)**.

---

## Headline Results

* **Top Drivers (Exploratory, $n = 5,570$):** **Quality & Durability (40.6%)** and **Fit & Sizing (35.2%)** drive **75.7%** of 1–2★ complaints; adding **Not as Described (12.5%)** covers **88.2%**. The mix is flat from 2014–2023 and unchanged across verified vs. unverified purchases.
* **The Self-Consistency Trap (Blind $n = 100$):** Two independent prompts on `gemini-3.5-flash-lite` agreed **93.0%** ($\kappa = 0.896$) with each other, but only **68.0%** ($\kappa = 0.555$, 95% CI `[58.3%, 76.3%]`) with a blind human labeler.
* **Disagreement Triage Works:** Prompt A accuracy drops from **72.0%** when prompts agree ($n=93$) to **14.3%** when they disagree ($n=7$, Fisher's exact $p = 0.0041$)—high precision (85.7%) as a human-review flag, though 81.2% of errors remain silent.
* **Error Audit Finding:** Inspecting all 32 blind validation misses revealed that uncalibrated single-human rubric drift and multi-complaint single-label overlap accounted for a large share of disagreements—underscoring why human-eval calibration must precede prompt tuning.

![LLM Reliability Audit](results/charts/02_llm_reliability_audit.png)

---

## Repository Structure

| File / Folder | Role |
| :--- | :--- |
| [`MEMO.md`](MEMO.md) | Executive AI PM case study with full findings, error audit, and recommendations |
| [`CRITERIA.md`](CRITERIA.md) | Pre-registered Taxonomy v1 and evaluation rules (locked before execution) |
| [`analysis.sql`](analysis.sql) | 7 pre-registered DuckDB SQL queries (Wilson 95% CIs, Cohen's $\kappa$ in SQL, `NTILE`, `LAG`) |
| `stage1_sample.py` | Streams 2.5M reviews into disjoint `discovery`, `dev`, `validation`, `analysis`, and `comparison_4_5` splits |
| `stage2_discovery.py` | Blind clustering on `discovery` ($n=300$) to stress-test Taxonomy v1 |
| `stage3_tag.py` | Dual-prompt (`PROMPT_A` + `PROMPT_B`) structured-output tagger with 100% ID catch-up verification |
| `stage4_validate.py` | Blind human-vs-LLM validation (accuracy, Wilson CIs, Cohen's $\kappa$, confusion matrix, A/B triage) |
| `stage5_analyze.py` | Streams `meta_Amazon_Fashion.jsonl.gz` (100% ASIN match), runs `analysis.sql`, exports leak-free tables |
| `stage6_charts.py` | Generates 4 publication-ready charts in `results/charts/` |
| `results/charts/` | Final PNG visuals embedded in `MEMO.md` |

---

## Reproducing the Pipeline

1. **Install dependencies:**
   ```bash
   python -m venv .venv
   # Windows: .venv\Scripts\activate
   pip install duckdb pandas google-genai pydantic scikit-learn matplotlib python-dotenv