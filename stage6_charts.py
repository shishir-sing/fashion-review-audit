"""Stage 6: Generate 4 clean portfolio charts and print yearly trends for final memo."""
import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RES = Path("results")
OUT = RES / "charts"
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#CCCCCC",
    "axes.linewidth": 0.8,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.dpi": 200,
    "savefig.bbox": "tight",
})

LABELS = {
    "quality_durability": "Quality & Durability",
    "fit_sizing": "Fit & Sizing",
    "not_as_described": "Not as Described",
    "delivery_packaging": "Delivery & Packaging",
    "other": "Other / Vague",
    "price_value": "Price / Value Only",
}
PALETTE = {
    "quality_durability": "#1F4E79",
    "fit_sizing": "#2E8B57",
    "not_as_described": "#D97706",
    "delivery_packaging": "#6B7280",
    "other": "#9CA3AF",
    "price_value": "#B91C1C",
}

def chart_1_themes() -> None:
    df = pd.read_csv(RES / "stage5_overall_themes.csv").sort_values("share", ascending=True)
    y = np.arange(len(df))
    x = df["share"] * 100
    err_lo = (df["share"] - df["ci_low"]) * 100
    err_hi = (df["ci_high"] - df["share"]) * 100
    colors = [PALETTE[t] for t in df["theme"]]

    fig, ax = plt.subplots(figsize=(8.2, 4.6))
    ax.barh(y, x, color=colors, height=0.62, alpha=0.92, label="Prompt A (primary)")
    ax.errorbar(x, y, xerr=[err_lo, err_hi], fmt="none", ecolor="#111827", elinewidth=1.2, capsize=3)
    ax.scatter(df["share_b"] * 100, y, color="#111827", marker="D", s=26, zorder=5, label="Prompt B (audit)")

    for yi, row in zip(y, df.itertuples()):
        ax.text(row.ci_high * 100 + 0.9, yi, f"{row.share*100:.1f}%  (n={int(row.k_a):,})", va="center", fontsize=8.8, color="#111827")

    ax.set_yticks(y)
    ax.set_yticklabels([LABELS[t] for t in df["theme"]])
    ax.set_xlim(0, 52)
    ax.set_xlabel("Share of 1–2 Star Reviews (%) with 95% Wilson CI")
    ax.set_title("Quality & Fit Drive 75.7% of 1–2 Star Amazon Fashion Reviews")
    ax.legend(frameon=False, loc="lower right", fontsize=8.5)
    fig.text(0.01, -0.02, "Source: Amazon Fashion 2023 (analysis split, n=5,570). Status: Exploratory / Unvalidated Tagger (blind kappa=0.555).", fontsize=7.8, color="#555555")
    fig.savefig(OUT / "01_theme_distribution.png")
    plt.close(fig)

def chart_2_reliability() -> None:
    m = json.loads((RES / "stage4_metrics.json").read_text(encoding="utf-8"))
    cm = pd.read_csv(RES / "stage4_confusion_matrix.csv", index_col=0)
    themes = ["fit_sizing", "quality_durability", "not_as_described", "delivery_packaging", "other", "price_value"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.5), gridspec_kw={"width_ratios": [1.05, 1.15]})

    # Left: Self-consistency trap & disagreement triage
    bars = [
        ("Prompt A vs B\n(self-consistency)", m["val_ab_agree"] * 100, "#94A3B8"),
        ("Prompt A vs Human\n(all n=100)", m["prompt_a_acc"] * 100, "#1F4E79"),
        ("Prompt A vs Human\n(A == B, n=93)", m["acc_when_ab_agree"] * 100, "#2E8B57"),
        ("Prompt A vs Human\n(A != B, n=7)", m["acc_when_ab_disagree"] * 100, "#B91C1C"),
    ]
    x1 = np.arange(len(bars))
    vals = [b[1] for b in bars]
    ax1.bar(x1, vals, color=[b[2] for b in bars], width=0.58)
    for xi, v in zip(x1, vals):
        ax1.text(xi, v + 2.0, f"{v:.1f}%", ha="center", fontsize=9, fontweight="bold", color="#111827")
    ax1.set_xticks(x1)
    ax1.set_xticklabels([b[0] for b in bars], fontsize=8.3)
    ax1.set_ylim(0, 108)
    ax1.set_ylabel("Agreement / Accuracy (%)")
    ax1.set_title("The Self-Consistency Trap (Blind n=100)")

    # Right: Human vs Prompt A counts (shows over/under-prediction)
    h_counts = [int(cm.loc[f"human_{t}"].sum()) for t in themes]
    p_counts = [int(cm[f"pred_{t}"].sum()) for t in themes]
    y2 = np.arange(len(themes))
    h = 0.36
    ax2.barh(y2 + h / 2, h_counts, height=h, color="#64748B", label="Blind Human (n=100)")
    ax2.barh(y2 - h / 2, p_counts, height=h, color="#1F4E79", label="Prompt A Predicted")
    for yi, hc, pc in zip(y2, h_counts, p_counts):
        ax2.text(max(hc, pc) + 0.8, yi, f"{pc - hc:+d}", va="center", fontsize=8.5,
                 color="#B91C1C" if abs(pc - hc) >= 5 else "#374151", fontweight="bold" if abs(pc - hc) >= 5 else "normal")
    ax2.set_yticks(y2)
    ax2.set_yticklabels([LABELS[t] for t in themes])
    ax2.invert_yaxis()
    ax2.set_xlim(0, 56)
    ax2.set_xlabel("Review Count in Validation Split (n=100)")
    ax2.set_title("Prediction Bias: Quality Absorbs Other Themes")
    ax2.legend(frameon=False, loc="lower right", fontsize=8.5)

    fig.text(0.01, -0.02, "Blind validation (n=100, gemini-3.5-flash-lite). Prompt A kappa=0.555; A vs B kappa=0.896. Error audit shows human rubric drift + multi-label overlap.", fontsize=7.8, color="#555555")
    fig.tight_layout()
    fig.savefig(OUT / "02_llm_reliability_audit.png")
    plt.close(fig)

def chart_3_trends() -> None:
    df = pd.read_csv(RES / "stage5_by_year.csv")
    yr_n = df.groupby("yr")["n"].first()
    valid_yrs = yr_n[yr_n >= 50].index.tolist()
    sub = df[df["yr"].isin(valid_yrs)].copy()

    fig, ax = plt.subplots(figsize=(8.6, 4.6))
    for theme in ["quality_durability", "fit_sizing", "not_as_described", "delivery_packaging"]:
        tdf = sub[sub["theme"] == theme].sort_values("yr")
        ax.plot(tdf["yr"], tdf["share"] * 100, marker="o", linewidth=2.0, markersize=5,
                color=PALETTE[theme], label=LABELS[theme])

    ax.set_xticks(valid_yrs)
    ax.set_xticklabels([f"{y}\n(n={int(yr_n[y])})" for y in valid_yrs], fontsize=8)
    ax.set_ylim(0, 55)
    ax.set_ylabel("Share of 1–2 Star Reviews (%)")
    ax.set_title("Complaint Mix Over Time (Years with n ≥ 50)")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(frameon=False, ncol=2, loc="upper right", fontsize=8.5)
    fig.text(0.01, -0.02, "Analysis split (years with n<50 omitted to prevent small-sample noise). Status: Exploratory / Unvalidated Tagger.", fontsize=7.8, color="#555555")
    fig.savefig(OUT / "03_theme_trends_by_year.png")
    plt.close(fig)

    # Print clean yearly pivot for verification
    piv = sub.pivot(index="yr", columns="theme", values="share").fillna(0) * 100
    piv["n"] = yr_n.loc[valid_yrs].astype(int)
    cols = ["n", "quality_durability", "fit_sizing", "not_as_described", "delivery_packaging", "other", "price_value"]
    print("\n=== YEARLY THEME SHARES (%) FOR YEARS WITH n >= 50 ===")
    print(piv[[c for c in cols if c in piv.columns]].round(1).to_string())

def chart_4_exploratory() -> None:
    pq = pd.read_csv(RES / "stage5_price_quartiles.csv")
    pq_fit = pq[pq["theme"] == "fit_sizing"].sort_values("price_quartile")
    stores = pd.read_csv(RES / "stage5_store_top.csv").sort_values("fit_share", ascending=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.5))

    # Left: Price quartiles
    x = np.arange(len(pq_fit))
    y = pq_fit["share"] * 100
    elo = (pq_fit["share"] - pq_fit["ci_low"]) * 100
    ehi = (pq_fit["ci_high"] - pq_fit["share"]) * 100
    ax1.bar(x, y, color="#2E8B57", alpha=0.88, width=0.55)
    ax1.errorbar(x, y, yerr=[elo, ehi], fmt="none", ecolor="#111827", elinewidth=1.2, capsize=4)
    for xi, r in zip(x, pq_fit.itertuples()):
        ax1.text(xi, r.ci_high * 100 + 1.5, f"{r.share*100:.1f}%", ha="center", fontsize=9, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels([f"Q{int(r.price_quartile)}\n${r.min_price:.0f}–${r.max_price:.0f}\n(n={int(r.n)})" for r in pq_fit.itertuples()], fontsize=8.3)
    ax1.set_ylim(0, 50)
    ax1.set_ylabel("Fit & Sizing Share (%) ± 95% Wilson CI")
    ax1.set_title("Fit Complaints Peak in Top Price Quartile\n(Exploratory: 14.3% Priced Subset, n=799)")

    # Right: Top stores
    ys = np.arange(len(stores))
    ax2.barh(ys, stores["fit_share"] * 100, color="#2E8B57", height=0.6, alpha=0.88)
    ax2.axvline(35.17, color="#111827", linestyle="--", linewidth=1.1, label="Category avg (35.2%)")
    for yi, r in zip(ys, stores.itertuples()):
        ax2.text(r.fit_share * 100 + 1.2, yi, f"{r.fit_share*100:.1f}% (n={int(r.n)})", va="center", fontsize=8.5)
    ax2.set_yticks(ys)
    ax2.set_yticklabels(stores["store"])
    ax2.set_xlim(0, 96)
    ax2.set_xlabel("Fit & Sizing Share of Store's 1–2★ Reviews (%)")
    ax2.set_title("Fast-Fashion Stores Over-Index on Fit Issues\n(Exploratory: Stores with n ≥ 20 Reviews)")
    ax2.legend(frameon=False, loc="lower right", fontsize=8.5)

    fig.text(0.01, -0.02, "Both panels are EXPLORATORY (unvalidated tagger; price missing on 85.7% of analysis rows; Q4 likely mixes structured apparel vs. Q1–Q2 accessories).", fontsize=7.8, color="#555555")
    fig.tight_layout()
    fig.savefig(OUT / "04_exploratory_price_and_stores.png")
    plt.close(fig)

def main() -> None:
    chart_1_themes()
    chart_2_reliability()
    chart_3_trends()
    chart_4_exploratory()
    print(f"\nSaved 4 charts to {OUT}/:")
    for p in sorted(OUT.glob("*.png")):
        print(f"  - {p.as_posix()}")

if __name__ == "__main__":
    main()