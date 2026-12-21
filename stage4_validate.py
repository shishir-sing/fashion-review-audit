"""Stage 4: Validate LLM tagger against blind human labels (n=100) and audit A/B disagreement."""
import json, math, sys
from pathlib import Path
import duckdb, pandas as pd
from sklearn.metrics import classification_report, cohen_kappa_score, confusion_matrix

DB_FILE = Path("data/samples.duckdb")
BLIND_CSV = Path("data/validation_blind.csv")
ALLOWED = [
    "fit_sizing", "quality_durability", "not_as_described",
    "delivery_packaging", "price_value", "other",
]

def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p)) / n + (z * z) / (4.0 * n * n))) / denom
    return (max(0.0, center - half), min(1.0, center + half))

def main() -> None:
    if not BLIND_CSV.exists():
        sys.exit(f"ERROR: Missing {BLIND_CSV}")
    if not DB_FILE.exists():
        sys.exit(f"ERROR: Missing {DB_FILE}")

    val_csv = pd.read_csv(BLIND_CSV, dtype=str, keep_default_na=False)
    for col in ("review_id", "human_theme"):
        if col not in val_csv.columns:
            sys.exit(f"ERROR: Column '{col}' missing from {BLIND_CSV}. Found: {list(val_csv.columns)}")

    val_csv["review_id"] = val_csv["review_id"].str.strip()
    val_csv["human_theme"] = val_csv["human_theme"].str.strip().str.lower()

    blanks = val_csv[val_csv["human_theme"] == ""]
    if not blanks.empty:
        sys.exit(
            f"ERROR: {len(blanks)} rows still have blank human_theme in {BLIND_CSV}. "
            f"First IDs: {blanks['review_id'].head(10).tolist()}"
        )

    bad = val_csv[~val_csv["human_theme"].isin(ALLOWED)]
    if not bad.empty:
        pairs = list(zip(bad["review_id"].head(10), bad["human_theme"].head(10)))
        sys.exit(f"ERROR: {len(bad)} invalid labels (allowed: {ALLOWED}). Examples: {pairs}")

    if val_csv["review_id"].duplicated().any():
        dups = val_csv[val_csv["review_id"].duplicated()]["review_id"].tolist()[:10]
        sys.exit(f"ERROR: Duplicate review_ids in {BLIND_CSV}: {dups}")

    con = duckdb.connect(str(DB_FILE))
    tagged = con.execute("SELECT review_id, split, theme_a, theme_b FROM tagged").df()
    val_raw = con.execute("SELECT review_id, rating, title, text FROM validation").df()

    val_tagged = tagged[tagged["split"] == "validation"].copy()
    if set(val_csv["review_id"]) != set(val_tagged["review_id"]):
        missing = sorted(set(val_tagged["review_id"]) - set(val_csv["review_id"]))[:5]
        extra = sorted(set(val_csv["review_id"]) - set(val_tagged["review_id"]))[:5]
        con.close()
        sys.exit(f"ERROR: ID mismatch vs. validation split. Missing={missing} Extra={extra}")

    val_labels = val_csv[["review_id", "human_theme"]].copy()
    con.execute("CREATE OR REPLACE TABLE validation_labels AS SELECT * FROM val_labels")
    con.close()

    m = (
        val_labels
        .merge(val_tagged[["review_id", "theme_a", "theme_b"]], on="review_id")
        .merge(val_raw, on="review_id")
        .sort_values("review_id")
    )

    n = len(m)
    k_a = int((m["theme_a"] == m["human_theme"]).sum())
    k_b = int((m["theme_b"] == m["human_theme"]).sum())
    k_ab_val = int((m["theme_a"] == m["theme_b"]).sum())
    ci_a_lo, ci_a_hi = wilson_ci(k_a, n)
    ci_b_lo, ci_b_hi = wilson_ci(k_b, n)

    kappa_a = float(cohen_kappa_score(m["human_theme"], m["theme_a"], labels=ALLOWED))
    kappa_b = float(cohen_kappa_score(m["human_theme"], m["theme_b"], labels=ALLOWED))
    kappa_ab_val = float(cohen_kappa_score(m["theme_a"], m["theme_b"], labels=ALLOWED))

    report_dict = classification_report(
        m["human_theme"], m["theme_a"], labels=ALLOWED, output_dict=True, zero_division=0
    )
    report_txt = classification_report(
        m["human_theme"], m["theme_a"], labels=ALLOWED, digits=3, zero_division=0
    )

    cm = confusion_matrix(m["human_theme"], m["theme_a"], labels=ALLOWED)
    cm_df = pd.DataFrame(
        cm,
        index=[f"human_{t}" for t in ALLOWED],
        columns=[f"pred_{t}" for t in ALLOWED],
    )
    Path("results").mkdir(exist_ok=True)
    cm_df.to_csv("results/stage4_confusion_matrix.csv")

    errors = m[m["theme_a"] != m["human_theme"]].copy()
    errors.to_csv("results/stage4_errors.csv", index=False)

    # Disagreement-as-confidence audit on validation (n=100)
    agree_df = m[m["theme_a"] == m["theme_b"]]
    dis_df = m[m["theme_a"] != m["theme_b"]]
    acc_when_agree = float((agree_df["theme_a"] == agree_df["human_theme"]).mean()) if len(agree_df) else None
    acc_when_dis = float((dis_df["theme_a"] == dis_df["human_theme"]).mean()) if len(dis_df) else None

    # Analysis-only (n=5,570) dual-prompt agreement (keeps validation isolated)
    ana = tagged[tagged["split"] == "analysis"].copy()
    ana_agree_n = int((ana["theme_a"] == ana["theme_b"]).sum())
    ana_agree_rate = ana_agree_n / len(ana)
    ana_kappa_ab = float(cohen_kappa_score(ana["theme_a"], ana["theme_b"], labels=ALLOWED))
    ct_ana = pd.crosstab(ana["theme_a"], ana["theme_b"]).reindex(index=ALLOWED, columns=ALLOWED, fill_value=0)
    ct_ana.to_csv("results/stage4_ab_crosstab_analysis.csv")

    print(f"=== STAGE 4 VALIDATION SUMMARY (blind n={n}) ===")
    print(f"Prompt A vs Human : {k_a}/{n} ({k_a/n:.1%}) | Wilson 95% CI [{ci_a_lo:.1%}, {ci_a_hi:.1%}] | Cohen's kappa = {kappa_a:.3f}")
    print(f"Prompt B vs Human : {k_b}/{n} ({k_b/n:.1%}) | Wilson 95% CI [{ci_b_lo:.1%}, {ci_b_hi:.1%}] | Cohen's kappa = {kappa_b:.3f}")
    print(f"Prompt A vs B (val): {k_ab_val}/{n} ({k_ab_val/n:.1%}) | Cohen's kappa = {kappa_ab_val:.3f}")
    print(f"Macro-F1 (Prompt A): {report_dict['macro avg']['f1-score']:.3f} | Weighted-F1: {report_dict['weighted avg']['f1-score']:.3f}")

    print("\n=== PER-THEME REPORT (Prompt A vs Human) ===")
    print(report_txt)

    print("=== CONFUSION MATRIX (rows=human, cols=Prompt A) ===")
    print(cm_df.to_string())

    print("\n=== DUAL-PROMPT DISAGREEMENT AS AN ERROR FLAG (val n=100) ===")
    if acc_when_agree is not None:
        print(f"  When A == B (n={len(agree_df):3d}): Prompt A accuracy = {acc_when_agree:.1%} ({int((agree_df['theme_a'] == agree_df['human_theme']).sum())}/{len(agree_df)})")
    if acc_when_dis is not None:
        print(f"  When A != B (n={len(dis_df):3d}): Prompt A accuracy = {acc_when_dis:.1%} ({int((dis_df['theme_a'] == dis_df['human_theme']).sum())}/{len(dis_df)})")
    else:
        print("  When A != B (n=  0): no disagreements in validation split.")

    print(f"\n=== ANALYSIS SPLIT ONLY: PROMPT A vs B (n={len(ana):,}) ===")
    print(f"  Exact agreement: {ana_agree_n:,}/{len(ana):,} ({ana_agree_rate:.1%}) | Disagreements: {len(ana)-ana_agree_n:,} | Cohen's kappa = {ana_kappa_ab:.3f}")

    print(f"\n=== ERRORS EXPORTED FOR REVIEW (n={len(errors)} -> results/stage4_errors.csv) ===")
    for r in errors.itertuples():
        snip = str(r.text).replace("\n", " ")[:95]
        print(f"  {r.review_id} | human={r.human_theme:18s} | A={r.theme_a:18s} | B={r.theme_b:18s} | {snip}")

    summary = {
        "validation_n": n,
        "prompt_a_acc": k_a / n,
        "prompt_a_wilson_95": [ci_a_lo, ci_a_hi],
        "prompt_a_kappa": kappa_a,
        "prompt_b_acc": k_b / n,
        "prompt_b_wilson_95": [ci_b_lo, ci_b_hi],
        "prompt_b_kappa": kappa_b,
        "val_ab_agree": k_ab_val / n,
        "val_ab_kappa": kappa_ab_val,
        "macro_f1": report_dict["macro avg"]["f1-score"],
        "weighted_f1": report_dict["weighted avg"]["f1-score"],
        "acc_when_ab_agree": acc_when_agree,
        "acc_when_ab_disagree": acc_when_dis,
        "n_ab_agree_val": len(agree_df),
        "n_ab_disagree_val": len(dis_df),
        "analysis_n": len(ana),
        "analysis_ab_agree_n": ana_agree_n,
        "analysis_ab_agree_rate": ana_agree_rate,
        "analysis_ab_kappa": ana_kappa_ab,
    }
    Path("results/stage4_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\nSaved: DuckDB table 'validation_labels', results/stage4_metrics.json, results/stage4_confusion_matrix.csv, results/stage4_ab_crosstab_analysis.csv, results/stage4_errors.csv")

if __name__ == "__main__":
    main()