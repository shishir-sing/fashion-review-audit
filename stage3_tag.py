"""Stage 3: Dual-prompt (Prompt A + Prompt B) LLM tagger with 100% ID verification."""
import argparse, sys, time
from pathlib import Path
from typing import Literal
import duckdb, pandas as pd
from google import genai
from google.genai import types
from pydantic import BaseModel
from config import require_config

DB_FILE = Path("data/samples.duckdb")
BATCH_SIZE = 50
SLEEP_SEC = 4.2  # Stays under 15 RPM Free Tier

Theme = Literal[
    "fit_sizing", "quality_durability", "not_as_described",
    "delivery_packaging", "price_value", "other",
]

class TagItem(BaseModel):
    review_id: str
    theme: Theme

class TagBatch(BaseModel):
    items: list[TagItem]

PROMPT_A = (
    "Classify each 1-2 star Amazon Fashion review into exactly ONE primary theme:\n"
    "- fit_sizing: too small/large, wrong proportions, awkward cut, uncomfortable fit\n"
    "- quality_durability: poor fabric/stitching, breakage, rips, shrinkage, odor, rapid wear, "
    "or functional/usability defects (e.g., broken clasps, unusable lenses/watches)\n"
    "- not_as_described: differs from listing photos, wrong color/style shown, misleading fabric, counterfeit\n"
    "- delivery_packaging: late/lost shipping, damaged/dirty package, wrong/missing item sent, return or customer-service friction\n"
    "- price_value: explicitly complains item is overpriced or too expensive for what it is (NOT generic 'waste of money' with no price context)\n"
    "- other: vague dislike (including generic 'don't waste your money' without a specific reason), gift/style regret not tied to a misleading listing, or none of the above\n"
    "Rules: Return every review_id exactly once. If multiple issues appear, pick the primary cause of the low rating.\n\nReviews:\n"
)

PROMPT_B = (
    "You are auditing 1-2 star online fashion complaints. For each review, diagnose the single root cause "
    "using this decision checklist (pick the strongest primary cause if multiple appear):\n"
    "1. Did fulfillment fail (shipping delay, damaged box, wrong/missing item shipped, return/seller hassle)? -> delivery_packaging\n"
    "2. Did the product page mislead the buyer (photo/color/material mismatch or fake item)? -> not_as_described\n"
    "3. Did the item fail to fit the buyer's body/size expectations? -> fit_sizing\n"
    "4. Did the item fail physically or functionally (cheap material, broke, tore, smelled, didn't work)? -> quality_durability\n"
    "5. Was the complaint purely about paying too much without a defect/fit/listing failure? -> price_value\n"
    "6. Otherwise (too vague, personal taste/gift mismatch) -> other\n"
    "Return every review_id exactly once.\n\nReviews:\n"
)

def call_batch(client: genai.Client, model: str, prompt: str, expected_ids: set[str]) -> dict[str, str]:
    for attempt in range(1, 6):
        try:
            resp = client.models.generate_content(
                model=model,
                contents=prompt,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=TagBatch,
                    temperature=0.0,
                ),
            )
            parsed = TagBatch.model_validate_json(resp.text)
            return {it.review_id: it.theme for it in parsed.items if it.review_id in expected_ids}
        except Exception as exc:
            if attempt == 5:
                raise
            wait = min(60, (2 ** attempt) * 3)
            print(f"  [retry {attempt}/5 in {wait}s] {str(exc)[:110]}")
            time.sleep(wait)
    return {}

def tag_prompt(client: genai.Client, model: str, df: pd.DataFrame, prompt_text: str, out_csv: Path, col: str) -> pd.DataFrame:
    done = pd.read_csv(out_csv) if out_csv.exists() else pd.DataFrame(columns=["review_id", col])
    done["review_id"] = done["review_id"].astype(str)
    for round_num in (1, 2, 3):  # Round 1 = main pass; Rounds 2-3 = catch any dropped IDs
        seen = set(done["review_id"])
        todo = df[~df["review_id"].isin(seen)]
        if todo.empty:
            break
        if round_num > 1:
            print(f"  [{col}] Catch-up pass {round_num}: {len(todo)} missing IDs...")
        step = BATCH_SIZE if round_num == 1 else 10
        for i in range(0, len(todo), step):
            chunk = todo.iloc[i : i + step]
            lines = [f"{r.review_id} | {str(r.title or '')[:80]} | {str(r.text)[:450]}" for r in chunk.itertuples()]
            got = call_batch(client, model, prompt_text + "\n".join(lines), set(chunk["review_id"]))
            if got:
                batch_df = pd.DataFrame([{"review_id": k, col: v} for k, v in got.items()])
                done = pd.concat([done, batch_df], ignore_index=True).drop_duplicates("review_id")
                done.to_csv(out_csv, index=False)
            print(f"  [{col}] {len(done)}/{len(df)} saved -> {out_csv.name}")
            time.sleep(SLEEP_SEC)
    missing = set(df["review_id"]) - set(done["review_id"])
    if missing:
        sys.exit(f"ERROR: {len(missing)} IDs still missing for {col}: {sorted(missing)[:5]}")
    return done

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["dev", "full"], required=True)
    args = parser.parse_args()

    api_key, model = require_config()
    if not DB_FILE.exists():
        sys.exit(f"ERROR: Missing {DB_FILE}")
    client = genai.Client(api_key=api_key)

    con = duckdb.connect(str(DB_FILE))
    if args.split == "dev":
        df = con.execute(
            "SELECT review_id, split, parent_asin, timestamp, verified_purchase, rating, title, text "
            "FROM dev ORDER BY review_id"
        ).df()
        con.close()
        print(f"=== STAGE 3A: DEV CHECK (n={len(df)}) | Model: {model} ===")
        a_df = tag_prompt(client, model, df, PROMPT_A, Path("results/stage3_dev_a.csv"), "theme_a")
        b_df = tag_prompt(client, model, df, PROMPT_B, Path("results/stage3_dev_b.csv"), "theme_b")
        merged = df.merge(a_df, on="review_id").merge(b_df, on="review_id")
        merged.to_csv("results/stage3_dev_tagged.csv", index=False)

        agree = (merged["theme_a"] == merged["theme_b"]).mean()
        print(f"\nDev Prompt A vs B agreement: {agree:.1%} ({(merged['theme_a'] == merged['theme_b']).sum()}/{len(merged)})")
        print("\nTheme A distribution on dev:")
        print(merged["theme_a"].value_counts().to_string())
        dis = merged[merged["theme_a"] != merged["theme_b"]]
        print(f"\n=== DISAGREEMENTS ON DEV (n={len(dis)}) ===")
        for r in dis.itertuples():
            snippet = str(r.text).replace("\n", " ")[:120]
            print(f"  {r.review_id} | A={r.theme_a:18s} | B={r.theme_b:18s} | {snippet}")
    else:
        df = con.execute(
            "SELECT review_id, split, parent_asin, timestamp, verified_purchase, rating, title, text "
            "FROM validation UNION ALL "
            "SELECT review_id, split, parent_asin, timestamp, verified_purchase, rating, title, text "
            "FROM analysis ORDER BY review_id"
        ).df()
        print(f"=== STAGE 3B: FULL TAGGING (validation+analysis, n={len(df)}) | Model: {model} ===")
        a_df = tag_prompt(client, model, df, PROMPT_A, Path("results/stage3_full_a.csv"), "theme_a")
        b_df = tag_prompt(client, model, df, PROMPT_B, Path("results/stage3_full_b.csv"), "theme_b")
        merged = df.merge(a_df, on="review_id").merge(b_df, on="review_id")
        out_cols = ["review_id", "split", "parent_asin", "timestamp", "verified_purchase", "rating", "theme_a", "theme_b"]
        tagged_df = merged[out_cols]
        con.execute("CREATE OR REPLACE TABLE tagged AS SELECT * FROM tagged_df")
        con.close()
        tagged_df.to_csv("results/stage3_tagged.csv", index=False)

        agree = (tagged_df["theme_a"] == tagged_df["theme_b"]).mean()
        print(f"\nSaved {len(tagged_df):,} rows -> DuckDB table 'tagged' & results/stage3_tagged.csv")
        print(f"Full Prompt A vs B agreement: {agree:.1%}")
        print("\nTheme A distribution (all 5,670 rows):")
        print(tagged_df["theme_a"].value_counts().to_string())

if __name__ == "__main__":
    main()