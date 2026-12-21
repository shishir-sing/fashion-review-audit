"""Stage 5: Load product metadata, run pre-registered analysis.sql, and export leak-free DuckDB tables."""
import gzip, json, math, sys
from pathlib import Path
import duckdb, pandas as pd

DB_FILE = Path("data/samples.duckdb")
META_FILE = Path("data/meta_Amazon_Fashion.jsonl.gz")
SQL_FILE = Path("analysis.sql")
OUT_DIR = Path("results")

def parse_price(val) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, (int, float)):
        f = float(val)
        return f if math.isfinite(f) and f > 0 else None
    s = str(val).strip().replace("$", "").replace(",", "")
    if not s or s.lower() in {"none", "null", "nan"}:
        return None
    try:
        f = float(s)
        return f if math.isfinite(f) and f > 0 else None
    except ValueError:
        return None

def load_meta_into_duckdb() -> None:
    if not META_FILE.exists():
        sys.exit(f"ERROR: Missing {META_FILE}")
    con = duckdb.connect(str(DB_FILE))
    asins_df = con.execute(
        "SELECT DISTINCT parent_asin FROM tagged WHERE parent_asin IS NOT NULL "
        "UNION SELECT DISTINCT parent_asin FROM comparison_4_5 WHERE parent_asin IS NOT NULL"
    ).df()
    target = set(asins_df["parent_asin"].astype(str))
    print(f"Streaming {META_FILE.name} for {len(target):,} unique parent_asin values...")

    found: dict[str, dict] = {}
    scanned = bad_json = 0
    with gzip.open(META_FILE, "rt", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            scanned += 1
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                bad_json += 1
                continue
            asin = obj.get("parent_asin")
            if asin not in target:
                continue
            price = parse_price(obj.get("price"))
            prev = found.get(asin)
            if prev is None or (prev["price"] is None and price is not None):
                found[asin] = {
                    "parent_asin": str(asin),
                    "price": price,
                    "store": str(obj["store"]).strip() if obj.get("store") else None,
                    "main_category": str(obj["main_category"]).strip() if obj.get("main_category") else None,
                    "product_title": str(obj["title"]).strip()[:140] if obj.get("title") else None,
                }
            if scanned % 200_000 == 0:
                print(f"  scanned {scanned:,} meta rows | matched {len(found):,}/{len(target):,}")

    meta_df = pd.DataFrame(
        list(found.values()),
        columns=["parent_asin", "price", "store", "main_category", "product_title"],
    )
    meta_df["price"] = pd.to_numeric(meta_df["price"], errors="coerce")
    con.execute("CREATE OR REPLACE TABLE meta AS SELECT * FROM meta_df")
    con.close()
    print(f"Saved DuckDB table 'meta': {len(meta_df):,}/{len(target):,} ASINs matched (scanned {scanned:,}, bad_json={bad_json})")

def split_sql_statements(sql_text: str) -> list[tuple[str, str]]:
    stmts, buf, header = [], [], []
    for line in sql_text.splitlines():
        stripped = line.strip()
        if stripped.startswith("--"):
            if not buf:
                header.append(stripped)
            continue
        if stripped:
            buf.append(line)
        if stripped.endswith(";"):
            stmt = "\n".join(buf).rstrip().rstrip(";")
            if stmt:
                stmts.append((" | ".join(header[-2:]), stmt))
            buf, header = [], []
    leftover = "\n".join(buf).strip().rstrip(";")
    if leftover:
        stmts.append((" | ".join(header[-2:]), leftover))
    return stmts

def run_preregistered_sql() -> None:
    if not SQL_FILE.exists():
        print("WARN: analysis.sql not found; skipping verbatim execution.")
        return
    mem = duckdb.connect(":memory:")
    mem.execute(f"ATTACH '{DB_FILE.as_posix()}' AS src (READ_ONLY)")
    mem.execute(
        "CREATE TABLE tagged AS SELECT review_id, parent_asin, timestamp, verified_purchase, "
        "rating, theme_a, theme_b FROM src.tagged"
    )
    mem.execute("CREATE TABLE validation AS SELECT review_id, human_theme FROM src.validation_labels")
    mem.execute("CREATE TABLE meta AS SELECT parent_asin, price, store FROM src.meta")

    print("\n=== PART A: VERBATIM analysis.sql (includes val rows in 'tagged'; check Part B for analysis-only) ===")
    for i, (label, stmt) in enumerate(split_sql_statements(SQL_FILE.read_text(encoding="utf-8")), 1):
        print(f"\n--- Q{i}: {label or '(unnamed)'} ---")
        try:
            res = mem.execute(stmt).df()
            res.to_csv(OUT_DIR / f"stage5_sql_q{i}.csv", index=False)
            print(f"({len(res)} rows -> results/stage5_sql_q{i}.csv)")
            print(res.head(12).to_string(index=False))
        except Exception as exc:
            print(f"  [ERROR running Q{i}] {exc}")
    mem.close()

def wilson_sql(k_expr: str, n_expr: str) -> str:
    z2 = "3.841458820694124"  # 1.95996^2
    z = "1.959963984540054"
    p = f"({k_expr}*1.0/{n_expr})"
    denom = f"(1.0 + {z2}/{n_expr})"
    ctr = f"({p} + {z2}/(2.0*{n_expr}))"
    half = f"({z}*sqrt(GREATEST(0.0, {p}*(1.0-{p})/{n_expr} + {z2}/(4.0*{n_expr}*{n_expr}))))"
    return (
        f"ROUND({p}, 4) AS share, "
        f"ROUND(GREATEST(0.0, ({ctr}-{half})/{denom}), 4) AS ci_low, "
        f"ROUND(LEAST(1.0, ({ctr}+{half})/{denom}), 4) AS ci_high"
    )

def run_clean_analysis_tables() -> None:
    con = duckdb.connect(str(DB_FILE), read_only=True)
    con.execute("CREATE TEMP VIEW ana AS SELECT * FROM tagged WHERE split = 'analysis'")

    cov = con.execute("""
        SELECT
            'analysis_1_2' AS grp,
            COUNT(*) AS n_reviews,
            COUNT(DISTINCT a.parent_asin) AS n_unique_asins,
            SUM(CASE WHEN m.parent_asin IS NOT NULL THEN 1 ELSE 0 END) AS meta_matched,
            SUM(CASE WHEN m.price IS NOT NULL THEN 1 ELSE 0 END) AS price_nonnull,
            SUM(CASE WHEN m.store IS NOT NULL THEN 1 ELSE 0 END) AS store_nonnull,
            ROUND(AVG(CASE WHEN CAST(a.verified_purchase AS BOOLEAN) THEN 1.0 ELSE 0.0 END), 4) AS verified_rate,
            ROUND(AVG(year(to_timestamp(a.timestamp/1000.0))), 2) AS mean_year,
            ROUND(MEDIAN(m.price), 2) AS median_price,
            ROUND(quantile_cont(m.price, 0.25), 2) AS p25_price,
            ROUND(quantile_cont(m.price, 0.75), 2) AS p75_price
        FROM ana a LEFT JOIN meta m USING (parent_asin)
        UNION ALL
        SELECT
            'comparison_4_5' AS grp,
            COUNT(*) AS n_reviews,
            COUNT(DISTINCT c.parent_asin) AS n_unique_asins,
            SUM(CASE WHEN m.parent_asin IS NOT NULL THEN 1 ELSE 0 END) AS meta_matched,
            SUM(CASE WHEN m.price IS NOT NULL THEN 1 ELSE 0 END) AS price_nonnull,
            SUM(CASE WHEN m.store IS NOT NULL THEN 1 ELSE 0 END) AS store_nonnull,
            ROUND(AVG(CASE WHEN CAST(c.verified_purchase AS BOOLEAN) THEN 1.0 ELSE 0.0 END), 4) AS verified_rate,
            ROUND(AVG(year(to_timestamp(c.timestamp/1000.0))), 2) AS mean_year,
            ROUND(MEDIAN(m.price), 2) AS median_price,
            ROUND(quantile_cont(m.price, 0.25), 2) AS p25_price,
            ROUND(quantile_cont(m.price, 0.75), 2) AS p75_price
        FROM comparison_4_5 c LEFT JOIN meta m USING (parent_asin)
    """).df()
    len_df = con.execute("""
        SELECT 'analysis_1_2' AS grp,
               ROUND(MEDIAN(length(trim(coalesce(text,'')))), 1) AS median_chars,
               ROUND(AVG(length(trim(coalesce(text,'')))), 1) AS mean_chars
        FROM analysis
        UNION ALL
        SELECT 'comparison_4_5' AS grp,
               ROUND(MEDIAN(length(trim(coalesce(text,'')))), 1) AS median_chars,
               ROUND(AVG(length(trim(coalesce(text,'')))), 1) AS mean_chars
        FROM comparison_4_5
    """).df()
    comp = cov.merge(len_df, on="grp")
    comp.to_csv(OUT_DIR / "stage5_comp_4_5_profile.csv", index=False)

    # 1. Overall theme_a vs theme_b sensitivity on analysis-only (n=5,570)
    overall = con.execute(f"""
        WITH a AS (SELECT theme_a AS theme, COUNT(*) AS k_a FROM ana GROUP BY 1),
             b AS (SELECT theme_b AS theme, COUNT(*) AS k_b FROM ana GROUP BY 1),
             tot AS (SELECT COUNT(*) AS n FROM ana)
        SELECT COALESCE(a.theme, b.theme) AS theme,
               COALESCE(k_a, 0) AS k_a, n, {wilson_sql("COALESCE(k_a,0)", "n")},
               COALESCE(k_b, 0) AS k_b, ROUND(COALESCE(k_b,0)*1.0/n, 4) AS share_b,
               ROUND((COALESCE(k_b,0) - COALESCE(k_a,0))*100.0/n, 2) AS diff_b_minus_a_pp
        FROM a FULL OUTER JOIN b ON a.theme = b.theme CROSS JOIN tot
        ORDER BY k_a DESC
    """).df()
    overall.to_csv(OUT_DIR / "stage5_overall_themes.csv", index=False)

    # 2. By year [CONFIRMATORY in CRITERIA, UNVALIDATED tagger]
    by_year = con.execute(f"""
        WITH t AS (
            SELECT year(to_timestamp(timestamp/1000.0)) AS yr, theme_a AS theme, COUNT(*) AS k
            FROM ana GROUP BY 1, 2
        ),
        n AS (SELECT yr, SUM(k) AS n FROM t GROUP BY 1)
        SELECT t.yr, t.theme, t.k, n.n, {wilson_sql("t.k", "n.n")}
        FROM t JOIN n USING (yr) ORDER BY t.yr, t.k DESC
    """).df()
    by_year.to_csv(OUT_DIR / "stage5_by_year.csv", index=False)

    # 3. Verified vs unverified [CONFIRMATORY in CRITERIA, UNVALIDATED tagger]
    verified = con.execute(f"""
        WITH t AS (
            SELECT CAST(verified_purchase AS BOOLEAN) AS verified, theme_a AS theme, COUNT(*) AS k
            FROM ana GROUP BY 1, 2
        ),
        n AS (SELECT verified, SUM(k) AS n FROM t GROUP BY 1)
        SELECT t.verified, t.theme, t.k, n.n, {wilson_sql("t.k", "n.n")}
        FROM t JOIN n USING (verified) ORDER BY t.verified DESC, t.k DESC
    """).df()
    verified.to_csv(OUT_DIR / "stage5_verified.csv", index=False)

    # 4. Price quartiles [EXPLORATORY] — non-null price rows only
    pq = con.execute(f"""
        WITH priced AS (
            SELECT a.theme_a AS theme, m.price,
                   NTILE(4) OVER (ORDER BY m.price) AS price_quartile
            FROM ana a JOIN meta m USING (parent_asin)
            WHERE m.price IS NOT NULL
        ),
        bounds AS (
            SELECT price_quartile, COUNT(*) AS n,
                   ROUND(MIN(price), 2) AS min_price, ROUND(MAX(price), 2) AS max_price
            FROM priced GROUP BY 1
        ),
        t AS (SELECT price_quartile, theme, COUNT(*) AS k FROM priced GROUP BY 1, 2)
        SELECT b.price_quartile, b.min_price, b.max_price, b.n, t.theme, t.k, {wilson_sql("t.k", "b.n")}
        FROM t JOIN bounds b USING (price_quartile)
        ORDER BY b.price_quartile, t.k DESC
    """).df()
    pq.to_csv(OUT_DIR / "stage5_price_quartiles.csv", index=False)

    # 5. YoY pp change [EXPLORATORY]
    yoy = con.execute("""
        WITH t AS (
            SELECT year(to_timestamp(timestamp/1000.0)) AS yr, theme_a AS theme, COUNT(*) AS k
            FROM ana GROUP BY 1, 2
        ),
        n AS (SELECT yr, SUM(k) AS n FROM t GROUP BY 1),
        s AS (SELECT t.yr, t.theme, t.k, n.n, t.k*1.0/n.n AS share FROM t JOIN n USING (yr))
        SELECT yr, theme, k, n, ROUND(share, 4) AS share,
               ROUND((share - LAG(share) OVER (PARTITION BY theme ORDER BY yr))*100, 2) AS yoy_pp
        FROM s ORDER BY theme, yr
    """).df()
    yoy.to_csv(OUT_DIR / "stage5_yoy.csv", index=False)

    # 6. Disputed vs undisputed validation accuracy
    disp = con.execute(f"""
        WITH v AS (
            SELECT t.theme_a = t.theme_b AS prompts_agree,
                   CASE WHEN t.theme_a = l.human_theme THEN 1 ELSE 0 END AS correct
            FROM tagged t JOIN validation_labels l USING (review_id)
            WHERE t.split = 'validation'
        )
        SELECT prompts_agree, SUM(correct) AS k_correct, COUNT(*) AS n,
               {wilson_sql("SUM(correct)", "COUNT(*)")}
        FROM v GROUP BY 1 ORDER BY prompts_agree DESC
    """).df()
    disp.to_csv(OUT_DIR / "stage5_disputed_vs_undisputed.csv", index=False)

    # 7. Store slice [EXPLORATORY, >=20 reviews]
    stores = con.execute("""
        SELECT m.store, COUNT(*) AS n,
               ROUND(AVG(CASE WHEN a.theme_a='fit_sizing' THEN 1.0 ELSE 0.0 END), 3) AS fit_share,
               ROUND(AVG(CASE WHEN a.theme_a='quality_durability' THEN 1.0 ELSE 0.0 END), 3) AS qual_share,
               ROUND(AVG(CASE WHEN a.theme_a='not_as_described' THEN 1.0 ELSE 0.0 END), 3) AS desc_share
        FROM ana a JOIN meta m USING (parent_asin)
        WHERE m.store IS NOT NULL
        GROUP BY 1 HAVING COUNT(*) >= 20
        ORDER BY n DESC LIMIT 15
    """).df()
    stores.to_csv(OUT_DIR / "stage5_store_top.csv", index=False)
    con.close()

    # Save metadata coverage JSON
    a_row = comp[comp["grp"] == "analysis_1_2"].iloc[0]
    c_row = comp[comp["grp"] == "comparison_4_5"].iloc[0]
    meta_summary = {
        "analysis_n": int(a_row["n_reviews"]),
        "analysis_meta_matched": int(a_row["meta_matched"]),
        "analysis_price_nonnull": int(a_row["price_nonnull"]),
        "analysis_price_pct": round(float(a_row["price_nonnull"] / a_row["n_reviews"]), 4),
        "analysis_store_nonnull": int(a_row["store_nonnull"]),
        "comp_4_5_n": int(c_row["n_reviews"]),
        "comp_4_5_price_nonnull": int(c_row["price_nonnull"]),
        "comp_4_5_price_pct": round(float(c_row["price_nonnull"] / c_row["n_reviews"]), 4),
    }
    (OUT_DIR / "stage5_meta_coverage.json").write_text(json.dumps(meta_summary, indent=2), encoding="utf-8")

    print("\n=== PART B: LEAK-FREE ANALYSIS SPLIT (n=5,570) — [EXPLORATORY / UNVALIDATED TAGGER] ===")
    print("\n[Metadata & 1-2★ vs 4-5★ Baseline Profile]")
    print(comp.to_string(index=False))
    print("\n[Overall Themes: Prompt A vs Prompt B Sensitivity]")
    print(overall.to_string(index=False))
    print("\n[Verified vs Unverified Purchases]")
    print(verified.to_string(index=False))
    print("\n[Price Quartiles — fit_sizing (EXPLORATORY, priced subset only)]")
    print(pq[pq["theme"] == "fit_sizing"].to_string(index=False))
    print("\n[Validation: Disputed vs Undisputed (A==B vs A!=B)]")
    print(disp.to_string(index=False))
    print("\n[Top Stores with >=20 Reviews (EXPLORATORY)]")
    print(stores.to_string(index=False) if len(stores) else "  (no store with >=20 reviews)")

def main() -> None:
    OUT_DIR.mkdir(exist_ok=True)
    if not DB_FILE.exists():
        sys.exit(f"ERROR: Missing {DB_FILE}")
    load_meta_into_duckdb()
    run_preregistered_sql()
    run_clean_analysis_tables()
    print("\nDone! Exported results/stage5_*.csv and results/stage5_meta_coverage.json.")

if __name__ == "__main__":
    main()