"""Reconstruct text-free results/validation_labels.csv (verified cell-for-cell
against stage4_confusion_matrix.csv), compute misclassification-adjusted theme
ranges (Point 4), and compute store-level Wilson 95% CIs (Point 5)."""
import math
from pathlib import Path
import numpy as np
import pandas as pd

RES = Path("results")
DATA = Path("data")
LABELS = [
    "fit_sizing",
    "quality_durability",
    "not_as_described",
    "delivery_packaging",
    "price_value",
    "other",
]

# ------------------------------------------------------------------
# 1. Point 8: Reconstruct & verify results/validation_labels.csv (NO review text)
# ------------------------------------------------------------------
val_ids = pd.read_csv(DATA / "validation_blind.csv")[["review_id"]]
tag_df = pd.read_csv(RES / "stage3_tagged.csv")[["review_id", "theme_a", "theme_b"]]
err_df = pd.read_csv(RES / "stage4_errors.csv")[["review_id", "human_theme"]]

val_export = (
    val_ids.merge(tag_df, on="review_id", how="inner")
    .merge(err_df, on="review_id", how="left")
    .sort_values("review_id")
)
# Rows not in stage4_errors.csv agreed with theme_a
val_export["human_theme"] = val_export["human_theme"].fillna(val_export["theme_a"])
val_export = val_export[["review_id", "human_theme", "theme_a", "theme_b"]]

assert len(val_export) == 100, f"Expected 100 rows, got {len(val_export)}"

# Prove 100% exact cell-for-cell match against saved confusion matrix
saved_cm_df = pd.read_csv(RES / "stage4_confusion_matrix.csv", index_col=0)
saved_cm = saved_cm_df.loc[
    [f"human_{l}" for l in LABELS], [f"pred_{l}" for l in LABELS]
].to_numpy(dtype=int)

rebuilt_cm = (
    pd.crosstab(val_export["human_theme"], val_export["theme_a"])
    .reindex(index=LABELS, columns=LABELS, fill_value=0)
    .to_numpy(dtype=int)
)
assert np.array_equal(saved_cm, rebuilt_cm), "Confusion matrix mismatch!"

val_export.to_csv(RES / "validation_labels.csv", index=False)
print(f"VERIFIED 100% confusion-matrix match -> wrote {RES / 'validation_labels.csv'} (100 rows, no review text)")

# ------------------------------------------------------------------
# 2. Point 4: Misclassification-adjusted plausible share ranges (B=20,000)
# ------------------------------------------------------------------
cm = saved_cm.astype(float)
ov = pd.read_csv(RES / "stage5_overall_themes.csv").set_index("theme")
raw_counts = np.array([ov.loc[l, "k_a"] for l in LABELS], dtype=float)
raw_shares = raw_counts / raw_counts.sum()

def calibrate(mat: np.ndarray, r_shares: np.ndarray) -> np.ndarray:
    col_sums = mat.sum(axis=0)
    cal = np.zeros_like(mat)
    for j in range(len(LABELS)):
        if col_sums[j] > 0:
            cal[:, j] = mat[:, j] / col_sums[j]
        else:
            cal[j, j] = 1.0
    return cal @ r_shares

adj_point = calibrate(cm, raw_shares)

pairs = np.array(
    [(i, j) for i in range(len(LABELS)) for j in range(len(LABELS)) for _ in range(int(cm[i, j]))]
)
rng = np.random.default_rng(42)
B = 20000
boot = np.zeros((B, len(LABELS)))
for b in range(B):
    samp = pairs[rng.integers(0, len(pairs), size=len(pairs))]
    bcm = np.zeros_like(cm)
    np.add.at(bcm, (samp[:, 0], samp[:, 1]), 1)
    boot[b] = calibrate(bcm, raw_shares)

adj_rows = []
for i, lbl in enumerate(LABELS):
    lo, hi = np.percentile(boot[:, i], [2.5, 97.5])
    adj_rows.append({
        "theme": lbl,
        "raw_share": round(float(raw_shares[i]), 4),
        "adj_share": round(float(adj_point[i]), 4),
        "plausible_low_95": round(float(lo), 4),
        "plausible_high_95": round(float(hi), 4),
    })
adj_df = pd.DataFrame(adj_rows).sort_values("raw_share", ascending=False)
adj_df.to_csv(RES / "stage5_misclassification_adjusted.csv", index=False)
print("\n=== Misclassification-Adjusted Plausible Ranges ===")
print(adj_df.to_string(index=False))

# ------------------------------------------------------------------
# 3. Point 5: Store-level fit_sizing Wilson 95% CIs
# ------------------------------------------------------------------
def wilson(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float, float]:
    p = k / n
    denom = 1 + z * z / n
    ctr = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return round(p, 4), round(max(0.0, ctr - half), 4), round(min(1.0, ctr + half), 4)

stores = pd.read_csv(RES / "stage5_store_top.csv")
store_rows = []
for r in stores.itertuples():
    k = int(round(r.fit_share * r.n))
    p, lo, hi = wilson(k, int(r.n))
    store_rows.append({
        "store": r.store,
        "k_fit": k,
        "n": int(r.n),
        "fit_share": p,
        "ci_low": lo,
        "ci_high": hi,
        "small_n_flag": int(r.n) < 30,
    })
store_ci_df = pd.DataFrame(store_rows).sort_values("fit_share", ascending=False)
store_ci_df.to_csv(RES / "stage5_store_ci.csv", index=False)
print("\n=== Store-Level Fit Share with 95% Wilson CIs ===")
print(store_ci_df.to_string(index=False))