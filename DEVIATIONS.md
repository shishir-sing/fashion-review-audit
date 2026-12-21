# Methodology & Scope Notes (Deviations Log)

`CRITERIA.md` has not been edited since the Stage 0 commit. This log documents practical adjustments made during execution while keeping the original pre-registered taxonomy and SQL queries intact.

| # | Adjustment | Handling & Rationale |
| :-: | :--- | :--- |
| 1 | Numeric pass/fail thresholds in `CRITERIA.md` were left as `[TBD]`. | Rather than retroactively setting thresholds after viewing results, the study is scoped as an **exploratory audit** rather than a binary pass/fail gate. |
| 2 | Error analysis identified 9 of 32 validation disagreements as borderline cases where the initial blind label drifted from `CRITERIA.md` definitions (4 `price_value`, 5 `other`). | To preserve blind-test integrity, the original `68.0%` accuracy ($\kappa = 0.555$) remains the locked headline. The `~77%` post-hoc adjudicated (single adjudicator) figure is reported strictly as a secondary sensitivity check and never used for verdicts. |
| 3 | An initial export of `results/validation_labels.csv` contained blank `human_theme` values after a local re-run of `stage1_sample.py` overwrote `data/validation_blind.csv`. | Resolved on `2026-12-22`: all 100 blind labels were deterministically recovered from locked `stage4_errors.csv` + `stage3_tagged.csv`, verified 100% cell-for-cell against `stage4_confusion_matrix.csv` and Prompt A/B $\kappa$ scores, and re-exported text-free. |
| 4 | Downstream theme shares depend on an exploratory tagger ($\kappa = 0.555$). | Rather than presenting raw counts as exact point estimates, Stage 5 pairs raw shares with two bootstrapped 95% sensitivity ranges (`as_labeled` and `post-hoc adjudicated, single adjudicator`). |