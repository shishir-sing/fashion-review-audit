# Pre-Registered Evaluation Criteria

- **Project:** Why fashion buyers give 1–2 stars, and can an LLM be trusted to read the reasons?
- **Status:** LOCKED before any data inspection or code execution
- **Date Locked:** 2026-12-20
- **Taxonomy Version:** v1

---

## 1. Taxonomy v1 (1–2 Star Fashion Reviews)

*Note: All examples below are `[SYNTHETIC EXAMPLE]` created strictly to clarify theme boundaries before seeing the dataset. They are never included in prompts, training, validation, or reported results.*

| Theme | Definition | Boundary / Exclusion Rule | Illustrative Example |
| :--- | :--- | :--- | :--- |
| `fit_sizing` | Item does not fit as expected (too small, too large, wrong proportions, awkward cut, inconsistent sizing, uncomfortable fit). | Use `fit_sizing` even if the buyer mentions following the size chart, *unless* they explicitly say the wrong size tag/item was shipped (then `delivery_packaging` or `not_as_described`). | `[SYNTHETIC EXAMPLE]` "Ordered my usual medium and couldn't even zip it up; the sleeves were also way too tight." |
| `quality_durability` | Poor materials, defects, bad stitching, rips, shrinkage after washing, broken zippers/clasps, smells, or rapid wear. | Use when the product itself is poorly made or fails in use. Do not use for purely subjective dislike of price unless paired with a defect (then apply multi-complaint rule). | `[SYNTHETIC EXAMPLE]` "The seam split along the pocket on the first wear and two buttons fell off in the wash." |
| `not_as_described` | Product differs materially from listing photos, color, fabric content, features, or description (including counterfeit/knockoff claims). | Use when the core complaint is a mismatch between the **listing** and the **received item** (e.g., listed as cotton, arrived polyester; color totally different from photo). | `[SYNTHETIC EXAMPLE]` "Listing showed deep navy blue linen, but what arrived is shiny bright purple polyester." |
| `delivery_packaging` | Late arrival, damaged/dirty packaging, missing pieces from order, wrong item/size/color shipped by warehouse, or return/refund friction. | Covers fulfillment, shipping, and seller/return logistics—not the inherent design or build of the item itself. | `[SYNTHETIC EXAMPLE]` "Arrived two weeks late in a torn bag with stains on the sleeve, and they sent me a small instead of a large." |
| `price_value` | Reviewer states the item is overpriced or not worth the money paid, without a more specific primary defect or fit failure. | Use as primary only when value-for-money is the central complaint. If they say "ripped immediately, waste of $40," the primary theme is `quality_durability` (and `price_value` can be secondary). | `[SYNTHETIC EXAMPLE]` "It's an okay basic tee, nothing wrong with it, just absurdly overpriced for how thin it is." |
| `other` | Low rating with no clear fit into the 5 themes above: vague/uninformative complaints ("hated it"), gift recipient preference, pure style regret not tied to misleading photos, or non-product issues. | Do not force ambiguous reviews into a specific theme. Track `other` share closely in Stage 2. | `[SYNTHETIC EXAMPLE]` "Bought this as a gift for my sister and she just didn't like the style." |

### Multi-Complaint Rule
- Every review gets **one `primary_theme`** and **at most one optional `secondary_theme`**.
- **`primary_theme`** = the main reason the buyer gave a 1–2 star rating.
- **Tie-breaker (applied in order if two complaints appear equally weighted):**
  1. The complaint explicitly linked to returning, discarding, or refusing to wear the item.
  2. The complaint given the most detail/words in the review.
  3. The first complaint mentioned in the review body.

---

## 2. Pre-Registered Validity Bar

The LLM tagger will be evaluated on the held-out validation set ($n = 100$, hand-labeled blind before viewing any AI output).

- **Decision rule:** Tagger outputs will be used for primary quantitative analysis **only if** all of the following are met on the held-out validation set:
  - Overall `primary_theme` accuracy (point estimate) >= [TBD]
  - Cohen's kappa between human and tagger (point estimate) >= [TBD]
  - Human intra-rater Cohen's kappa on the 30-review re-label check >= [TBD]
- **Fallback rule if the bar is NOT met:** Results will still be reported, but explicitly labeled **exploratory / unvalidated**, and the memo will recommend fixing the taxonomy or tagger before making product decisions.
- **Immutability rule:** These thresholds and Taxonomy v1 will not be edited after viewing data or results. Any taxonomy revision after Stage 2 will be saved separately as `CRITERIA_v2.md` with the date, and v1 results will be retained for comparison.

---

## 3. Scored Fields
The analysis tag is the output of tagging prompt A (`theme_a`). Prompt B (`theme_b`) is used only to flag disputed reviews.

## 4. Planned Analyses
All analyses are computed in DuckDB SQL. Confirmatory: theme share with Wilson 95% intervals by year, theme share for verified vs unverified purchases, and accuracy on disputed vs undisputed validation reviews. Exploratory (must be labelled as such in every report): `fit_sizing` share by price quartile, and year-over-year change in theme share.