import math
from pathlib import Path
import numpy as np
import pandas as pd

RES = Path("results")
DATA = Path("data")

# ------------------------------------------------------------------
# 1. Point 8: Export results/validation_labels.csv (IDs + labels only, NO review text)
# ------------------------------------------------------------------
val_df = pd.read_csv(DATA / "validation_blind.csv")
tag_df = pd.read_csv(RES / "stage3_tagged.csv")

# Detect human label column safely
human_col = next(c for c in ["human_theme", "my_theme", "label", "theme"] if c in val_df.columns)
val_export = (
    val_df[["review_id", human_col]]
    .rename(columns={human_col: "human_theme"})
    .merge(tag_df[["review_id", "theme_a", "theme_b"]], on="review_id", how="inner")
    .sort_values("review_id")
)
assert len(val_export) == 100, f"Expected 100 validation rows, got {len(val_export)}"
assert list(val_export.columns) == ["review_id", "human_theme", "theme_a", "theme_b"]
val_export.to_csv(RES / "validation_labels.csv", index=False)
print(f"Wrote {RES / 'validation_labels.csv'} ({len(val_export)} rows, no review text)")

# ------------------------------------------------------------------
# 2. Point 4: Propagate confusion-matrix misclassification into plausible share ranges
# ------------------------------------------------------------------
labels = ["fit_sizing", "quality_durability", "not_as_described", "delivery_packaging", "price_value", "other"]
cm_df = pd.read_csv(RES / "stage4_confusion_matrix.csv", index_col=0)
cm = cm_df.loc[[f"human_{l}" for l in labels], [f"pred_{l}" for l in labels]].to_numpy(dtype=float)

ov = pd.read_csv(RES / "stage5_overall_themes.csv").set_index("theme")
raw_counts = np.array([ov.loc[l, "k_a"] for l in labels], dtype=float)
raw_shares = raw_counts / raw_counts.sum()

def calibrate(mat, r_shares):
    col_sums = mat.sum(axis=0)
    cal = np.zeros_like(mat)
    for j in range(len(labels)):
        if col_sums[j] > 0:
            cal[:, j] = mat[:, j] / col_sums[j]
        else:
            cal[j, j] = 1.0  # fallback when a class had 0 predictions in validation
    return cal @ r_shares

adj_point = calibrate(cm, raw_shares)

# Nonparametric bootstrap of the 100 validation pairs (B = 20,000, seed = 42)
pairs = np.array([(i, j) for i in range(len(labels)) for j in range(len(labels)) for _ in range(int(cm[i, j]))])
rng = np.random.default_rng(42)
B = 20000
boot = np.zeros((B, len(labels)))
for b in range(B):
    samp = pairs[rng.integers(0, len(pairs), size=len(pairs))]
    bcm = np.zeros_like(cm)
    np.add.at(bcm, (samp[:, 0], samp[:, 1]), 1)
    boot[b] = calibrate(bcm, raw_shares)

adj_rows = []
for i, lbl in enumerate(labels):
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
def wilson(k, n, z=1.959963984540054):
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