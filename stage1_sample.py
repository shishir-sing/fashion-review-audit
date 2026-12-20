"""Stage 1: Stream Amazon_Fashion.jsonl.gz with DuckDB and create disjoint splits."""
from pathlib import Path
import sys
import duckdb

DATA_FILE = Path("data/Amazon_Fashion.jsonl.gz")
DB_FILE = Path("data/samples.duckdb")
BLIND_CSV = Path("data/validation_blind.csv")
SEED = 42
N_LOW, N_HIGH = 6000, 1000
SPLITS = (300, 30, 100)  # discovery, dev, validation; rest -> analysis

READ_EXPR = f"""
read_json('{DATA_FILE.as_posix()}', format='newline_delimited', columns={{
    rating: 'DOUBLE', title: 'VARCHAR', text: 'VARCHAR', timestamp: 'BIGINT',
    verified_purchase: 'BOOLEAN', helpful_vote: 'BIGINT', parent_asin: 'VARCHAR'
}})"""

CLEAN_COND = (
    "text IS NOT NULL AND length(trim(text)) > 0 "
    "AND regexp_matches(text, '[A-Za-z]') "
    "AND (length(regexp_replace(text, '[[:ascii:]]', '', 'g')) * 1.0 / length(text)) <= 0.20"
)


def main() -> None:
    if not DATA_FILE.exists():
        sys.exit(f"ERROR: Missing input file: {DATA_FILE}")
    if DB_FILE.exists():
        DB_FILE.unlink()

    con = duckdb.connect(str(DB_FILE))
    try:
        con.execute("SET threads = 1;")
        counts = con.execute(f"""
            SELECT
                COUNT(*) AS total_rows,
                SUM((text IS NULL OR length(trim(text)) = 0)::INT) AS dropped_empty,
                SUM((text IS NOT NULL AND length(trim(text)) > 0 AND NOT ({CLEAN_COND}))::INT) AS dropped_non_english,
                SUM(({CLEAN_COND})::INT) AS kept_clean,
                SUM(({CLEAN_COND} AND rating <= 2)::INT) AS eligible_1_2,
                SUM(({CLEAN_COND} AND rating >= 4)::INT) AS eligible_4_5
            FROM {READ_EXPR}
        """).fetchone()

        keys = ["total_rows", "dropped_empty", "dropped_non_english",
                "kept_clean", "eligible_1_2", "eligible_4_5"]
        stats = dict(zip(keys, counts))
        if stats["eligible_1_2"] < N_LOW or stats["eligible_4_5"] < N_HIGH:
            sys.exit(f"ERROR: Not enough clean rows to sample: {stats}")

        con.execute(f"""
            CREATE TABLE low_raw AS
            SELECT * FROM (SELECT * FROM {READ_EXPR} WHERE rating <= 2 AND {CLEAN_COND})
            USING SAMPLE reservoir({N_LOW} ROWS) REPEATABLE ({SEED});
        """)
        con.execute("SELECT setseed(0.42);")
        d1, d2, d3 = SPLITS[0], SPLITS[0] + SPLITS[1], sum(SPLITS)
        con.execute(f"""
            CREATE TABLE low_shuffled AS
            SELECT 'L' || lpad(rn::VARCHAR, 5, '0') AS review_id,
                   CASE WHEN rn <= {d1} THEN 'discovery'
                        WHEN rn <= {d2} THEN 'dev'
                        WHEN rn <= {d3} THEN 'validation'
                        ELSE 'analysis' END AS split,
                   rating, title, text, timestamp, verified_purchase, helpful_vote, parent_asin
            FROM (
                SELECT *, row_number() OVER (ORDER BY rnd) AS rn
                FROM (SELECT *, random() AS rnd FROM low_raw)
            );
        """)
        con.execute("DROP TABLE low_raw;")

        for name in ("discovery", "dev", "validation", "analysis"):
            con.execute(f"CREATE TABLE {name} AS SELECT * FROM low_shuffled WHERE split = '{name}';")

        con.execute(f"""
            CREATE TABLE comparison_4_5 AS
            SELECT 'H' || lpad((row_number() OVER ())::VARCHAR, 5, '0') AS review_id,
                   'comparison_4_5' AS split,
                   rating, title, text, timestamp, verified_purchase, helpful_vote, parent_asin
            FROM (SELECT * FROM {READ_EXPR} WHERE rating >= 4 AND {CLEAN_COND})
            USING SAMPLE reservoir({N_HIGH} ROWS) REPEATABLE ({SEED});
        """)

        con.execute("CREATE TABLE validation_labels (review_id VARCHAR PRIMARY KEY, human_theme VARCHAR);")
        con.execute(f"""
            COPY (SELECT review_id, rating, title, text, '' AS human_theme FROM validation ORDER BY review_id)
            TO '{BLIND_CSV.as_posix()}' (HEADER, DELIMITER ',');
        """)

        con.execute("CREATE TABLE sampling_log (metric VARCHAR, value BIGINT);")
        con.executemany("INSERT INTO sampling_log VALUES (?, ?)",
                        [("seed", SEED), *stats.items()])

        print("=== STAGE 1 SAMPLING LOG (DuckDB, seed=42) ===")
        for k, v in stats.items():
            print(f"  {k:22s}: {v:,}")
        print("\n=== SAVED TABLES IN data/samples.duckdb ===")
        for tbl in ("discovery", "dev", "validation", "analysis", "comparison_4_5", "validation_labels"):
            n = con.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()[0]
            print(f"  {tbl:22s}: {n:,} rows")
        overlap = con.execute("""
            SELECT COUNT(*) FROM (
                SELECT review_id FROM discovery UNION ALL SELECT review_id FROM dev
                UNION ALL SELECT review_id FROM validation UNION ALL SELECT review_id FROM analysis
            ) GROUP BY review_id HAVING COUNT(*) > 1
        """).fetchall()
        print(f"\nDisjoint check (duplicate IDs across splits): {len(overlap)}")
        print(f"Blind validation CSV exported to: {BLIND_CSV}")
    except Exception as exc:
        sys.exit(f"ERROR during Stage 1 sampling: {exc}")
    finally:
        con.close()


if __name__ == "__main__":
    main()