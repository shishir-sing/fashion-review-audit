"""Stage 2: Blind AI theme discovery vs. Taxonomy v1 coverage on discovery split (n=300)."""
import json, sys, time
from pathlib import Path
from typing import Literal
import duckdb, pandas as pd
from google import genai
from google.genai import types
from pydantic import BaseModel
from config import require_config

DB_FILE = Path("data/samples.duckdb")
REASONS_CSV = Path("results/stage2_free_reasons.csv")
GROUPS_JSON = Path("results/stage2_discovered_groups.json")
V1_CSV = Path("results/stage2_v1_check.csv")
BATCH_SIZE = 25

V1Theme = Literal[
    "fit_sizing", "quality_durability", "not_as_described",
    "delivery_packaging", "price_value", "other",
]

class ReasonItem(BaseModel):
    review_id: str
    reason: str

class ReasonBatch(BaseModel):
    items: list[ReasonItem]

class ThemeGroup(BaseModel):
    group_name: str
    description: str
    review_ids: list[str]

class DiscoveryGroups(BaseModel):
    groups: list[ThemeGroup]

class V1Item(BaseModel):
    review_id: str
    v1_theme: V1Theme

class V1Batch(BaseModel):
    items: list[V1Item]

BLIND_PROMPT = (
    "You are analyzing 1-2 star online fashion reviews. For each review, state the single "
    "main reason the buyer was unhappy in 3-8 plain words. Do not use a predefined list of "
    "categories; describe what the buyer actually complained about.\n\nReviews:\n"
)
GROUP_PROMPT = (
    "Group these 300 short buyer complaint reasons from 1-2 star fashion reviews into 6-10 "
    "mutually exclusive, concrete themes. Assign every review_id to exactly one group.\n\n"
)
V1_PROMPT = (
    "Classify each 1-2 star fashion review into exactly ONE Taxonomy v1 theme:\n"
    "- fit_sizing: too small/large, bad proportions, awkward cut, uncomfortable fit\n"
    "- quality_durability: poor fabric/stitching, defects, rips, shrinkage, smell, rapid wear\n"
    "- not_as_described: differs from listing photos, color, fabric content, or counterfeit\n"
    "- delivery_packaging: late, damaged/dirty box, missing/wrong item shipped, return friction\n"
    "- price_value: overpriced/not worth money without a more specific primary defect or fit issue\n"
    "- other: vague, gift preference, style regret not tied to misleading listing, or none of above\n"
    "If multiple complaints exist, pick the main reason for the low rating.\n\nReviews:\n"
)

def call_llm(client: genai.Client, model: str, prompt: str, schema: type[BaseModel]):
    for attempt in range(1, 6):
        try:
            resp = client.models.generate_content(
                model=model,
                contents=prompt,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=schema,
                    temperature=0.0,
                ),
            )
            return schema.model_validate_json(resp.text)
        except Exception as exc:
            if attempt == 5:
                raise
            wait = 2 ** attempt
            print(f"  [retry {attempt}/5 in {wait}s] {exc}")
            time.sleep(wait)

def run_batches(client, model, df, out_csv: Path, base_prompt: str, schema, id_col="review_id"):
    done = pd.read_csv(out_csv) if out_csv.exists() else pd.DataFrame(columns=[id_col])
    seen = set(done[id_col].astype(str))
    todo = df[~df[id_col].astype(str).isin(seen)]
    for i in range(0, len(todo), BATCH_SIZE):
        chunk = todo.iloc[i : i + BATCH_SIZE]
        lines = [f"{r.review_id} | {str(r.title or '')[:80]} | {str(r.text)[:450]}" for r in chunk.itertuples()]
        parsed = call_llm(client, model, base_prompt + "\n".join(lines), schema)
        batch_df = pd.DataFrame([it.model_dump() for it in parsed.items])
        done = pd.concat([done, batch_df], ignore_index=True).drop_duplicates(subset=[id_col])
        done.to_csv(out_csv, index=False)
        print(f"  Saved {len(done)}/{len(df)} -> {out_csv.name}")
    return done

def main() -> None:
    api_key, model = require_config()
    if not DB_FILE.exists():
        sys.exit(f"ERROR: Missing {DB_FILE}. Run stage1_sample.py first.")
    client = genai.Client(api_key=api_key)
    con = duckdb.connect(str(DB_FILE), read_only=True)
    disc = con.execute("SELECT review_id, rating, title, text FROM discovery ORDER BY review_id").df()
    con.close()

    print(f"Loaded discovery split: n={len(disc)} | Model: {model}")
    print("\n[Step 2A] Extracting blind reasons (no taxonomy shown)...")
    reasons = run_batches(client, model, disc, REASONS_CSV, BLIND_PROMPT, ReasonBatch)

    print("\n[Step 2B] Grouping blind reasons...")
    if GROUPS_JSON.exists():
        groups = DiscoveryGroups.model_validate_json(GROUPS_JSON.read_text(encoding="utf-8"))
    else:
        reason_lines = "\n".join(f"{r.review_id}: {r.reason}" for r in reasons.itertuples())
        groups = call_llm(client, model, GROUP_PROMPT + reason_lines, DiscoveryGroups)
        GROUPS_JSON.write_text(groups.model_dump_json(indent=2), encoding="utf-8")

    print("\n[Step 2C] Checking Taxonomy v1 coverage on discovery split...")
    v1_df = run_batches(client, model, disc, V1_CSV, V1_PROMPT, V1Batch)

    print("\n=== DISCOVERED BLIND GROUPS (Judge these yourself) ===")
    g_rows = []
    for g in sorted(groups.groups, key=lambda x: len(x.review_ids), reverse=True):
        print(f"  {g.group_name:28s} | n={len(g.review_ids):3d} ({len(g.review_ids)/len(disc):.1%}) | {g.description}")
        for rid in g.review_ids:
            g_rows.append({"review_id": rid, "blind_group": g.group_name})

    print("\n=== TAXONOMY v1 DISTRIBUTION ON DISCOVERY (n=300) ===")
    v1_counts = v1_df["v1_theme"].value_counts()
    for theme, cnt in v1_counts.items():
        print(f"  {theme:22s}: {cnt:3d} ({cnt/len(v1_df):.1%})")

    merged = pd.DataFrame(g_rows).drop_duplicates("review_id").merge(v1_df, on="review_id", how="outer")
    other_sub = merged[merged["v1_theme"] == "other"]
    print(f"\n=== BLIND GROUPS MAPPING TO v1 'other' (n={len(other_sub)}/{len(v1_df)}) ===")
    print(other_sub["blind_group"].fillna("(unassigned)").value_counts().to_string())

if __name__ == "__main__":
    main()