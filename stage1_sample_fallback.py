"""Stage 1 Fallback: Pure Python gzip streaming + reservoir sampling -> DuckDB tables."""
import gzip, json, random, re, sys
from pathlib import Path
import duckdb, pandas as pd

DATA_FILE = Path("data/Amazon_Fashion.jsonl.gz")
DB_FILE = Path("data/samples.duckdb")
BLIND_CSV = Path("data/validation_blind.csv")
SEED, N_LOW, N_HIGH = 42, 6000, 1000
ASCII_LETTER = re.compile(r"[A-Za-z]")
FIELDS = ("rating", "title", "text", "timestamp", "verified_purchase", "helpful_vote", "parent_asin")

def is_clean(text: str | None) -> tuple[bool, str]:
    if not text or not text.strip():
        return False, "empty"
    if not ASCII_LETTER.search(text):
        return False, "non_english"
    non_ascii = sum(1 for ch in text if ord(ch) > 127)
    return (False, "non_english") if (non_ascii / len(text)) > 0.20 else (True, "ok")

def reservoir_push(res: list, item: dict, seen: int, k: int, rng: random.Random) -> None:
    if len(res) < k:
        res.append(item)
    else:
        j = rng.randint(0, seen - 1)
        if j < k:
            res[j] = item

def main() -> None:
    if not DATA_FILE.exists():
        sys.exit(f"ERROR: Missing {DATA_FILE}")
    rng = random.Random(SEED)
    stats = dict.fromkeys(["total_rows", "dropped_empty", "dropped_non_english",
                           "kept_clean", "eligible_1_2", "eligible_4_5"], 0)
    low_res, high_res = [], []

    with gzip.open(DATA_FILE, "rt", encoding="utf-8") as fh:
        for line in fh:
            stats["total_rows"] += 1
            rec = json.loads(line)
            ok, reason = is_clean(rec.get("text"))
            if not ok:
                stats[f"dropped_{reason}"] += 1
                continue
            stats["kept_clean"] += 1
            row = {f: rec.get(f) for f in FIELDS}
            rating = row["rating"]
            if rating is not None and rating <= 2:
                stats["eligible_1_2"] += 1
                reservoir_push(low_res, row, stats["eligible_1_2"], N_LOW, rng)
            elif rating is not None and rating >= 4:
                stats["eligible_4_5"] += 1
                reservoir_push(high_res, row, stats["eligible_4_5"], N_HIGH, rng)

    rng.shuffle(low_res)
    for i, r in enumerate(low_res, 1):
        r["review_id"] = f"L{i:05d}"
        r["split"] = "discovery" if i <= 300 else "dev" if i <= 330 else "validation" if i <= 430 else "analysis"
    for i, r in enumerate(high_res, 1):
        r["review_id"], r["split"] = f"H{i:05d}", "comparison_4_5"

    if DB_FILE.exists():
        DB_FILE.unlink()
    con = duckdb.connect(str(DB_FILE))
    low_df, high_df = pd.DataFrame(low_res), pd.DataFrame(high_res)
    for name in ("discovery", "dev", "validation", "analysis"):
        sub = low_df[low_df["split"] == name]
        con.execute(f"CREATE TABLE {name} AS SELECT * FROM sub")
    con.execute("CREATE TABLE comparison_4_5 AS SELECT * FROM high_df")
    con.execute("CREATE TABLE validation_labels (review_id VARCHAR PRIMARY KEY, human_theme VARCHAR)")
    val_df = low_df[low_df["split"] == "validation"][["review_id", "rating", "title", "text"]].copy()
    val_df["human_theme"] = ""
    val_df.to_csv(BLIND_CSV, index=False)
    con.close()
    print("Fallback complete:", stats)

if __name__ == "__main__":
    main()