# Dataset schema and sentiment labeling design

This contract was defined before generation. The raw CSV now contains 3,000
synthetic reviews generated under it; see [Generation results](dataset_generation.md).
Examples below are hand-authored annotation illustrations, not dataset records.

## Schema

Store CSV as UTF-8 with a header in this order. Quote text containing commas,
quotes, or newlines using standard CSV escaping. No field may be missing/null.

| Column | Typed representation | Rules and purpose |
| --- | --- | --- |
| `review_id` | string | Nonblank unique record identifier, stable after creation; metadata only. |
| `template_id` | string | `family_id:sentiment:variant`; registered family, valid label, positive integer variant. All paraphrases and slot substitutions inherit their original family. Metadata only. |
| `product_category` | string | One of `electronics`, `clothing`, `home`, `books`, `beauty`; metadata for coverage analysis only. |
| `review_text` | string | Nonblank natural-language product review; the sole model input. Preserve raw wording/noise. |
| `rating` | integer | 1–5 inclusive with the label constraints below; audit metadata only. CSV readers must explicitly convert to integer before validation. Booleans, floats, and numeric strings are not accepted by the typed validator. |
| `sentiment` | string | Exactly `negative`, `neutral`, or `positive`; model target. |
| `review_date` | string | Real calendar date in exact `YYYY-MM-DD` format; metadata only. Future generation must choose a documented date window independently of sentiment and split. |

`src/schema.py` defines column names, permitted ratings, family registry,
validation, and partitioning. `src/config.py` defines paths, product categories,
sentiment labels, seed 42, and a default generation target of 3,000 records. `CATEGORIES`
remains an alias for sentiment categories for compatibility; use
`PRODUCT_CATEGORIES` for product groups. Label encoding is negative=0, neutral=1,
positive=2. The configured target must be checked against the actual CSV size.

## Labeling policy — decide before generation

1. Freeze this policy and the family split registry before generating text or
   assigning ratings. Plan sentiment, product category, style, and family
   coverage independently; every family supports all three sentiment branches.
2. Choose the intended label and a family/branch. Write text expressing that
   stance without revealing the label, rating, template ID, or split.
3. Review the actual text against these rules, without seeing a numeric rating.
   Revise or exclude text that fails its intended label. Do not force ambiguous
   cases into neutral merely to meet a quota. A second reviewer should adjudicate
   uncertain cases; exclude unresolved cases and record the reason separately.
4. Only after text/label agreement, assign a compatible integer rating. Review
   consistency again. Dates and product slots must not encode the target.

| Label | Text decision rule | Permitted rating |
| --- | --- | --- |
| negative | Overall dissatisfaction, failure, regret, or rejection dominates. | 1 or 2 |
| neutral | Explicitly average/indifferent, factual without an evaluative stance, or genuinely balanced aspects with no dominant verdict. | 3 |
| positive | Overall satisfaction, useful performance, approval, or recommendation dominates. | 4 or 5 |

Mixed reviews follow the overall verdict and the relative importance of the
aspects. A minor defect does not erase explicit strong satisfaction; a minor
benefit does not erase a major failure. A final clause helps interpret the text
but is not an automatic label override. Negation is interpreted with its scope:
“not useful” expresses a different stance from “not disappointing.” Do not label
by isolated keywords or by a universal “but” rule. Sarcasm, contradictory
verdicts, unclear negation, and uninterpretable noise require review/exclusion.
Short reviews still need an interpretable stance. Long reviews need a coherent
overall meaning. Typos, punctuation, casing, and shorthand must not change labels.

Ratings measure intensity within the agreed sentiment: reserve 1/5 for clear
strong dissatisfaction/satisfaction and 2/4 for milder negative/positive stances.
These intensity distinctions are annotation guidance; the validator enforces
integer range and label compatibility, not subjective intensity or semantics.
`validate_record` cannot establish that review text actually expresses its label.

## Feature leakage boundary

The declared feature allowlist is `MODEL_FEATURES = ("review_text",)` and the
target is `sentiment`. Never include rating, identifiers, template family,
category, date, or encoded versions of those columns in model features. In
particular, ratings reveal labels by construction and would make evaluation
misleading. Never concatenate metadata to text. Do not inject star counts or
numeric ratings into generated wording. Rating/label consistency is an audit
check, not a model or a text-labeling algorithm.

Fit vocabulary, vectorizers, preprocessing learned from data, and model
parameters on training data only. Reserve the test set for final evaluation.

## Template families and separation

`template_id` identifies a template variant, not a row and not a split feature.
For example, `mixed_tradeoff:positive:1` belongs to family `mixed_tradeoff`.
New variants, substitutions, paraphrases, noise versions, and sentiment branches
of that family must retain the same family prefix. Changing an ID cannot make a
paraphrase an independent test family.

| Style | Training family | Held-out test family | Structural distinction |
| --- | --- | --- | --- |
| mixed | `mixed_tradeoff` | `mixed_expectation` | Aspect tradeoff plus verdict vs expectation compared with experience. |
| negated | `negated_quality` | `negated_repurchase` | Negated product judgment vs negated future purchase decision. |
| short | `short_verdict` | `short_reaction` | Brief direct verdict vs brief outcome reaction. |
| long | `long_usage` | `long_comparison` | Repeated-use narrative vs comparison of needs with observations. |
| noisy | `noisy_typing` | `noisy_shorthand` | Mild typos/repeated punctuation vs shorthand/irregular case. |

Short examples target 1–5 whitespace-separated words; long examples target at
least 50. Mixed, negated, and noisy are overlapping linguistic properties, not
additional labels. A family's style is its primary coverage dimension, not a
claim that reviews contain only that property. Length/style checks are editorial
guidelines rather than generic schema rejection rules.

All three sentiment branches and all product categories should appear in both
splits when generation begins. Allocate records across cells deliberately and
report actual counts. Five families are reserved for each split; this is a
50/50 family allocation, not a guaranteed row ratio. Day 5 generation uses an
80/20 row quota: 2,400 training rows and 600 test rows. Within each split, rows
are balanced across sentiment, style/family, and product category.

`partition_records` applies the fixed registry without random row splitting.
It validates records, rejects duplicate IDs and exact text duplicates across
splits after casefolding/whitespace normalization, and returns copies grouped
under `train` and `test`. It never creates files or records. Empty inputs/splits
are allowed during design; require both nonempty splits and coverage of every
label/category before training. Reject or revise cross-split near-duplicates
through an additional semantic/manual review: exact normalization cannot detect
paraphrases, punctuation variants, or all template leakage.

For model selection, derive validation folds only from training families, grouping
by the family prefix rather than the full template ID. Do not use held-out test
families for tuning. Family assignments are versioned source configuration;
seed 42 is for future sampling inside the approved split, not reassignment of
families. Evaluate synthetic results as template generalization, not evidence of
performance on real customer reviews.

## Annotation illustrations

These examples explain labels, including subtle cases. They are not a complete
template library or balanced dataset. Product references are illustrative slots.

| Style / family branch | Example review | Label | Rationale |
| --- | --- | --- | --- |
| mixed / `mixed_tradeoff:positive:1` | The headphones feel a little heavy, but the sound is excellent and I am happy with them overall. | positive | Explicit overall satisfaction outweighs a minor drawback. |
| mixed / `mixed_expectation:neutral:1` | I expected the bag to be roomy and light. It is roomy but heavier than I wanted, so overall it is just average. | neutral | Balanced experience with an explicit average verdict. |
| negated / `negated_quality:positive:1` | This kettle is not disappointing; it heats quickly and works well. | positive | Negated disappointment plus clear approval. |
| negated / `negated_repurchase:negative:1` | I would not buy this lamp again because it flickers constantly. | negative | Negated repurchase grounded in product failure. |
| short / `short_verdict:negative:1` | Completely unusable. | negative | Brief, unambiguous rejection. |
| short / `short_reaction:neutral:1` | Met only basic needs. | neutral | Adequate outcome without strong approval or rejection. |
| noisy / `noisy_typing:negative:1` | teh zipper broke again!!! really disappointed | negative | Typo and punctuation preserve clear dissatisfaction. |
| noisy / `noisy_shorthand:positive:1` | v happy w/ this, DOES what i need :) | positive | Shorthand and casing preserve clear satisfaction. |

Long / `long_usage:neutral:1`:

> I have used this storage box every day for several weeks. The lid closes as
> described, and the size matches the listed measurements. The handles are easy
> to reach, although carrying it is no different from carrying my old box. It
> holds the items I bought it for. Nothing has failed, but nothing has impressed
> me either. Overall, I consider it an ordinary, adequate purchase.

Label: **neutral**. A coherent repeated-use account ends in an average verdict;
the absence of a failure alone does not imply positive sentiment.

Long / `long_comparison:positive:1`:

> Before buying this desk lamp, I needed something that would light a small
> workspace without taking up much room. Compared with those needs, the lamp
> has worked very well. The base fits beside my monitor, the light reaches my
> notebook, and the controls are easy to find. I would prefer a longer cable,
> but that small limitation does not affect my work. Overall, I am pleased
> with the purchase and would choose it again.

Label: **positive**. Several useful outcomes and clear satisfaction outweigh a
minor limitation. No rating is shown so the text decision stands on its own.

## Verification

Run `.\.venv\Scripts\python.exe -m pytest -q`. Schema tests exercise column
membership, every permitted rating/label pair, invalid values/dates, template
branch agreement, family coverage, split membership, and duplicate detection.
Tests use small in-memory fixtures; they do not populate the CSV.
