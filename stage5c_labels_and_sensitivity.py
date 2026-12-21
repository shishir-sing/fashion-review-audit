"""Step 2 audit script:
(a) Fail-closed export of results/validation_labels.csv (no review text).
(b) Three-way theme share sensitivity table (raw, as_labeled, and
    post-hoc adjudicated, single adjudicator) written to
    results/stage5_adjusted_three_way.csv and printed as Markdown.
"""

from pathlib import Path
import numpy as np
import pandas as pd

RES = Path("results")
DATA = Path("data")
VALID_THEMES = [
    "fit_sizing",
    "quality_durability",
    "not_as_described",
    "delivery_packaging",
    "price_value",
    "other",
]
VALID_SET = set(VALID_THEMES)


def export_validation_labels() -> None:
    """Fail-closed export of text-free results/validation_labels.csv."""
    vb_path = DATA / "validation_blind.csv"
    tag_path = RES / "stage3_tagged.csv"
    out_path = RES / "validation_labels.csv"

    if not vb_path.exists():
        print(f"ERROR: {vb_path} not found. SKIPPED")
        return

    vb = pd.read_csv(vb_path, dtype=str, keep_default_na=False)
    if "human_theme" not in vb.columns or "review_id" not in vb.columns:
        print("ERROR: data/validation_blind.csv missing required columns. SKIPPED")
        return

    cleaned = vb["human_theme"].str.strip().str.lower()
    blank_mask = cleaned == ""
    invalid_mask = (~blank_mask) & (~cleaned.isin(VALID_SET))

    n_blank = int(blank_mask.sum())
    n_invalid = int(invalid_mask.sum())

    if len(vb) != 100 or n_blank > 0 or n_invalid > 0:
        print(
            f"Validation label check failed: rows={len(vb)}, "
            f"blank={n_blank}, invalid={n_invalid}. SKIPPED"
        )
        return

    vb_clean = pd.DataFrame(
        {"review_id": vb["review_id"].str.strip(), "human_theme": cleaned}
    )
    tag = pd.read_csv(tag_path, dtype=str, keep_default_na=False)[
        ["review_id", "theme_a", "theme_b"]
    ]
    tag["review_id"] = tag["review_id"].str.strip()

    merged = vb_clean.merge(tag, on="review_id", how="inner").sort_values("review_id")
    assert len(merged) == 100, f"Expected 100 merged rows, got {len(merged)}"
    assert list(merged.columns) == ["review_id", "human_theme", "theme_a", "theme_b"]

    merged.to_csv(out_path, index=False)
    print(f"Wrote {out_path} ({len(merged)} rows, text-free, 0 blank, 0 invalid).")


def adjust_shares(cm: np.ndarray, raw_shares: np.ndarray) -> tuple[np.ndarray, list[str]]:
    """Compute confusion-adjusted shares P(true | pred) @ raw_shares."""
    col_sums = cm.sum(axis=0)
    cal = np.zeros_like(cm, dtype=float)
    zero_cols: list[str] = []
    for j in range(len(VALID_THEMES)):
        if col_sums[j] > 0:
            cal[:, j] = cm[:, j] / col_sums[j]
        else:
            cal[j, j] = 1.0
            zero_cols.append(VALID_THEMES[j])
    return cal @ raw_shares, zero_cols


def bootstrap_adjusted(
    cm: np.ndarray, raw_shares: np.ndarray, b_iters: int = 20000, seed: int = 42
) -> tuple[np.ndarray, np.ndarray]:
    """Nonparametric bootstrap of the 100 validation pairs."""
    pairs = np.array(
        [
            (i, j)
            for i in range(len(VALID_THEMES))
            for j in range(len(VALID_THEMES))
            for _ in range(int(cm[i, j]))
        ]
    )
    rng = np.random.default_rng(seed)
    boot = np.zeros((b_iters, len(VALID_THEMES)), dtype=float)
    for b in range(b_iters):
        samp = pairs[rng.integers(0, len(pairs), size=len(pairs))]
        bcm = np.zeros_like(cm, dtype=float)
        np.add.at(bcm, (samp[:, 0], samp[:, 1]), 1)
        boot[b], _ = adjust_shares(bcm, raw_shares)
    return np.percentile(boot, 2.5, axis=0), np.percentile(boot, 97.5, axis=0)


def build_three_way_sensitivity() -> None:
    """Compute raw, as_labeled, and post-hoc adjudicated (single adjudicator) shares."""
    ov = pd.read_csv(RES / "stage5_overall_themes.csv").set_index("theme")
    raw_counts = np.array([ov.loc[t, "k_a"] for t in VALID_THEMES], dtype=float)
    raw_shares = raw_counts / raw_counts.sum()

    cm_df = pd.read_csv(RES / "stage4_confusion_matrix.csv", index_col=0)
    cm = cm_df.loc[
        [f"human_{t}" for t in VALID_THEMES], [f"pred_{t}" for t in VALID_THEMES]
    ].to_numpy(dtype=int)
    assert cm.sum() == 100, f"Expected 100 validation observations, got {cm.sum()}"

    # Version 2: as_labeled
    as_lab, zero_cols = adjust_shares(cm, raw_shares)
    as_lo, as_hi = bootstrap_adjusted(cm, raw_shares, b_iters=20000, seed=42)

    # Version 3: post-hoc adjudicated, single adjudicator
    cm_ph = cm.copy()
    idx = {t: i for i, t in enumerate(VALID_THEMES)}
    pv_q = cm_ph[idx["price_value"], idx["quality_durability"]]
    oth_q = cm_ph[idx["other"], idx["quality_durability"]]
    assert pv_q >= 4, f"Insufficient count in (price_value, quality_durability): {pv_q}"
    assert oth_q >= 5, f"Insufficient count in (other, quality_durability): {oth_q}"

    cm_ph[idx["price_value"], idx["quality_durability"]] -= 4
    cm_ph[idx["other"], idx["quality_durability"]] -= 5
    cm_ph[idx["quality_durability"], idx["quality_durability"]] += 9

    ph, _ = adjust_shares(cm_ph, raw_shares)
    ph_lo, ph_hi = bootstrap_adjusted(cm_ph, raw_shares, b_iters=20000, seed=42)

    raw_acc = float(np.trace(cm) / cm.sum())
    ph_acc = float(np.trace(cm_ph) / cm_ph.sum())
    pred_counts = cm.sum(axis=0)

    rows = []
    for i, theme in enumerate(VALID_THEMES):
        n_pred = int(pred_counts[i])
        flag_parts = []
        if n_pred < 10:
            flag_parts.append(f"thin evidence ({n_pred} predictions)")
        if theme in zero_cols:
            flag_parts.append("0 predictions: diagonal fallback = 1")
        rows.append(
            {
                "theme": theme,
                "val_predictions": n_pred,
                "raw_share": round(float(raw_shares[i]), 4),
                "as_labeled_share": round(float(as_lab[i]), 4),
                "as_labeled_low_95": round(float(as_lo[i]), 4),
                "as_labeled_high_95": round(float(as_hi[i]), 4),
                "posthoc_adjudicated_single_adjudicator_share": round(float(ph[i]), 4),
                "posthoc_adjudicated_single_adjudicator_low_95": round(float(ph_lo[i]), 4),
                "posthoc_adjudicated_single_adjudicator_high_95": round(float(ph_hi[i]), 4),
                "evidence_flag": "; ".join(flag_parts),
            }
        )

    out_df = pd.DataFrame(rows).sort_values("raw_share", ascending=False)
    out_csv = RES / "stage5_adjusted_three_way.csv"
    out_df.to_csv(out_csv, index=False)

    print(f"\nWrote {out_csv}")
    print(f"Raw accuracy (locked): {raw_acc:.2f}")
    print(f"Post-hoc adjudicated, single adjudicator accuracy (not for headline/verdict): {ph_acc:.2f}")
    if zero_cols:
        print(f"Flagged 0-prediction column(s) using diagonal = 1 fallback: {', '.join(zero_cols)}")

    print("\n| Theme | Raw (%) | As-Labeled Adjusted [95% Range] | Post-Hoc Adjudicated, Single Adjudicator [95% Range] | Evidence Note |")
    print("| :--- | :---: | :---: | :---: | :--- |")
    for r in out_df.itertuples():
        raw_s = f"{r.raw_share * 100:.1f}%"
        as_s = (
            f"{r.as_labeled_share * 100:.1f}% "
            f"[{r.as_labeled_low_95 * 100:.1f}%, {r.as_labeled_high_95 * 100:.1f}%]"
        )
        ph_s = (
            f"{r.posthoc_adjudicated_single_adjudicator_share * 100:.1f}% "
            f"[{r.posthoc_adjudicated_single_adjudicator_low_95 * 100:.1f}%, "
            f"{r.posthoc_adjudicated_single_adjudicator_high_95 * 100:.1f}%]"
        )
        print(f"| `{r.theme}` | {raw_s} | {as_s} | {ph_s} | {r.evidence_flag} |")


if __name__ == "__main__":
    export_validation_labels()
    build_three_way_sensitivity()