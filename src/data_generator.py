"""Finite, seeded synthetic review generation. Run: python -m src.data_generator."""

import argparse
from collections import Counter
import csv
from datetime import date, timedelta
from itertools import product
import json
import os
from pathlib import Path
import random
import tempfile

from .config import DATASET_SIZE, PRODUCT_CATEGORIES, RANDOM_SEED, RAW_DATASET_PATH, SENTIMENT_LABELS
from .schema import DATASET_COLUMNS, RATINGS_BY_SENTIMENT, TEMPLATE_FAMILIES, partition_records, template_family
from .utils import validate_path

PRODUCTS = {
    "electronics": ("speaker", "headphones", "keyboard", "mouse", "charger", "webcam", "tablet", "microphone", "radio", "monitor"),
    "clothing": ("jacket", "shirt", "sweater", "scarf", "coat", "hoodie", "hat", "cardigan", "vest", "raincoat"),
    "home": ("lamp", "cushion", "rug", "kettle", "basket", "shelf", "curtain", "blanket", "mirror", "organizer"),
    "books": ("novel", "cookbook", "biography", "dictionary", "anthology", "guidebook", "atlas", "workbook", "textbook", "memoir"),
    "beauty": ("moisturizer", "cleanser", "shampoo", "conditioner", "lipstick", "sunscreen", "lotion", "mascara", "toner", "concealer"),
}
MODIFIERS = ("new", "basic", "small", "standard", "everyday", "regular")
START_DATE = date(2025, 1, 1)
END_DATE = date(2025, 12, 31)

# Labels are chosen before these branches. Ratings never influence wording.
VERDICTS = {
    "negative": ("disappointing", "frustrating", "unsatisfactory"),
    "neutral": ("average", "ordinary", "unremarkable"),
    "positive": ("excellent", "delightful", "impressive"),
}
STANCES = {
    "negative": "I am dissatisfied overall and regret this purchase",
    "neutral": "I feel neither pleased nor disappointed overall; it is an average purchase",
    "positive": "I am pleased overall and glad I chose it",
}
MIXED = {
    "negative": "it looks appealing, but using it is frustrating",
    "neutral": "it has useful aspects and equally noticeable drawbacks",
    "positive": "it has a minor drawback, but using it is a pleasure",
}
NEGATED = {
    "negative": "not satisfying, and the result leaves me disappointed",
    "neutral": "not exceptional and not disappointing; it is simply average",
    "positive": "not disappointing at all; the result leaves me satisfied",
}
REPURCHASE = {
    "negative": "I would not choose it again because it falls short of my needs",
    "neutral": "I would not favor or avoid it next time because it is merely adequate",
    "positive": "I would not hesitate to choose it again because it meets my needs very well",
}

# Each structural frame is a stable variant. Sentiment branches and all slot
# substitutions retain the registered family, including noise and paraphrases.
FRAMES = {
    "mixed_tradeoff": (
        "With this {modifier} {item}, {mixed}. Overall, {stance}.",
        "My {modifier} {item} involves a tradeoff: {mixed}. In the end, {stance}.",
        "For the {modifier} {item}, the balance is clear: {mixed}. On balance, {stance}.",
    ),
    "mixed_expectation": (
        "I expected a lot from the {modifier} {item}. In practice, {mixed}. Looking back, {stance}.",
        "Before ordering the {modifier} {item}, I had certain expectations. After trying it, {mixed}. My conclusion is that {stance}.",
        "What I imagined for the {modifier} {item} differs from my experience: {mixed}. Taking that into account, {stance}.",
    ),
    "negated_quality": (
        "This {modifier} {item} is {negated}.",
        "After using the {modifier} {item}, I find it {negated}.",
        "My verdict on the {modifier} {item}: {negated}.",
    ),
    "negated_repurchase": (
        "Thinking about replacing my {modifier} {item}, {repurchase}.",
        "If I needed another {modifier} {item}, {repurchase}.",
        "For a future purchase of a {modifier} {item}, {repurchase}.",
    ),
    "short_verdict": (
        "{modifier} {item}: {verdict}.",
        "{verdict} {modifier} {item}.",
        "{modifier} {item} feels {verdict}.",
    ),
    "short_reaction": (
        "Found this {modifier} {item} {verdict}.",
        "Using {modifier} {item}: {verdict}.",
        "Tried {modifier} {item}; {verdict}.",
    ),
    "long_usage": (
        "I have used this {modifier} {item} repeatedly over several weeks. I tried it during my usual routine rather than judging it only when I opened the package. I paid attention to how it fitted into daily life and whether the experience remained consistent. After considering those different occasions, my verdict is {verdict}. Taking the whole experience into account, {stance}.",
        "The {modifier} {item} has been part of my routine for a while now. I wanted to give it enough time before writing about it, so I returned to it on different days and considered the experience carefully. The first impression was only one part of my decision. After that longer period, I would describe it as {verdict}. To sum up my experience, {stance}.",
        "Over the past few weeks I have spent time with the {modifier} {item} in several ordinary situations. I considered the initial experience as well as what happened after repeated use, rather than concentrating on the packaging alone. That gave me a clearer view of what the purchase meant for my routine. My overall assessment is {verdict}; {stance}.",
    ),
    "long_comparison": (
        "Before ordering a {modifier} {item}, I thought carefully about what I needed from the purchase. I compared those needs with my observations after it arrived, including the initial experience and how it fitted into my plans later. I also considered whether my expectations had been realistic in the first place. Looking at the comparison as a whole, the outcome is {verdict}. Based on that comparison, {stance}.",
        "My reason for choosing a {modifier} {item} was to address a particular need in my routine. Instead of judging it from appearance alone, I compared the experience with what I had hoped to achieve. I considered both my first reaction and my thoughts after spending more time with it. That comparison leads me to call the result {verdict}. With those expectations in mind, {stance}.",
        "When searching for a {modifier} {item}, I had a fairly clear idea of the experience I wanted. After the purchase, I compared that idea with several observations rather than relying on a single moment. I thought about the initial impression, the place it had in my routine, and my response after more time. Relative to those expectations, it is {verdict}. My final view is that {stance}.",
    ),
    "noisy_typing": (
        "teh {modifier} {item} is {verdict}!!! {stance}.",
        "my {modifier} {item}... {verdict}!! thats my view; {stance}.",
        "this {modifier} {item} feels {verdict}... reallly, {stance}!!",
    ),
    "noisy_shorthand": (
        "imo this {modifier} {item} = {verdict}; overall {stance} ..",
        "tbh, {modifier} {item}: {verdict}. OVERALL {stance}.",
        "fwiw the {modifier} {item} is {verdict} ... {stance}, thats it",
    ),
}


def _text_key(text: str) -> str:
    """Comparison only: never replace or clean saved raw wording."""
    return " ".join(text.casefold().split())


def _allocate(total: int, cells: int) -> list[int]:
    quotient, remainder = divmod(total, cells)
    return [quotient + (index < remainder) for index in range(cells)]


def generate_reviews(size: int = DATASET_SIZE, seed: int = RANDOM_SEED) -> list[dict]:
    """Generate balanced labels/styles/categories with an 80/20 row split.

    Exhaustively enumerate finite slot combinations per cell, then sample without
    replacement. If a cell cannot meet its quota, fail without returning partial
    data. No retry loop, artificial ID suffix in text, or filesystem side effects.
    """
    if type(size) is not int or size <= 0:
        raise ValueError("size must be a positive integer.")
    if type(seed) is not int:
        raise ValueError("seed must be an integer.")
    rng = random.Random(seed)
    records, seen = [], set()
    test_size = size // 5
    for split, count in (("train", size - test_size), ("test", test_size)):
        families = [f for f in TEMPLATE_FAMILIES if f.split == split]
        # Sentiment is assigned first; each label has all styles and categories.
        cells = list(product(SENTIMENT_LABELS, families, PRODUCT_CATEGORIES))
        for (sentiment, family, category), quota in zip(cells, _allocate(count, len(cells))):
            candidates = {}
            for (variant, frame), item, modifier in product(
                enumerate(FRAMES[family.family_id], 1), PRODUCTS[category], MODIFIERS
            ):
                text = frame.format(
                    modifier=modifier, item=item, verdict=VERDICTS[sentiment][variant - 1],
                    stance=STANCES[sentiment], mixed=MIXED[sentiment],
                    negated=NEGATED[sentiment], repurchase=REPURCHASE[sentiment],
                )
                key = _text_key(text)
                if key not in seen:
                    candidates.setdefault(key, (text, variant))
            if quota > len(candidates):
                raise ValueError(
                    f"Cannot generate {size} unique reviews with current quotas: "
                    f"{split}/{family.family_id}/{sentiment}/{category} requests "
                    f"{quota}, but only {len(candidates)} unique candidates exist. "
                    "Reduce size or add genuine template/slot variation."
                )
            for text, variant in rng.sample(list(candidates.values()), quota):
                seen.add(_text_key(text))
                records.append({
                    "review_id": f"review-{len(records) + 1:06d}",
                    "template_id": f"{family.family_id}:{sentiment}:{variant}",
                    "product_category": category,
                    "review_text": text,
                    "rating": rng.choice(RATINGS_BY_SENTIMENT[sentiment]),
                    "sentiment": sentiment,
                    "review_date": (START_DATE + timedelta(days=rng.randrange((END_DATE - START_DATE).days + 1))).isoformat(),
                })
    rng.shuffle(records)
    partition_records(records)
    return records


def summarize(records: list[dict]) -> dict:
    """Inspect existing records without modifying their content."""
    splits = partition_records(records)
    return {
        "rows": len(records),
        "unique_texts": len({r["review_text"] for r in records}),
        "unique_normalized_texts": len({_text_key(r["review_text"]) for r in records}),
        "sentiments": dict(sorted(Counter(r["sentiment"] for r in records).items())),
        "ratings": dict(sorted(Counter(r["rating"] for r in records).items())),
        "categories": dict(sorted(Counter(r["product_category"] for r in records).items())),
        "styles": dict(sorted(Counter(template_family(r["template_id"]).style for r in records).items())),
        "splits": {name: len(rows) for name, rows in splits.items()},
        "families": dict(sorted(Counter(template_family(r["template_id"]).family_id for r in records).items())),
        "templates": dict(sorted(Counter(r["template_id"] for r in records).items())),
    }


def save_reviews(records: list[dict], path: str | Path = RAW_DATASET_PATH) -> Path:
    """Validate completely before atomically replacing a project CSV."""
    partition_records(records)
    if len({_text_key(r["review_text"]) for r in records}) != len(records):
        raise ValueError("Cannot save duplicate review_text values.")
    destination = validate_path(path, must_exist=False, kind="file")
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="", dir=destination.parent, delete=False) as handle:
            temporary = Path(handle.name)
            writer = csv.DictWriter(handle, fieldnames=DATASET_COLUMNS)
            writer.writeheader()
            writer.writerows(records)
        os.replace(temporary, destination)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return destination


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=int, default=DATASET_SIZE)
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    parser.add_argument("--output", type=Path, default=RAW_DATASET_PATH)
    args = parser.parse_args()
    try:
        records = generate_reviews(args.size, args.seed)
        summary = summarize(records)
        output = save_reviews(records, args.output)
    except (ValueError, OSError) as exc:
        parser.exit(1, f"Generation failed: {exc}\n")
    print(f"Saved raw synthetic dataset to {output}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
