"""Dataset contract, family assignments, and validation; no data generation."""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import date
import re

from .config import PRODUCT_CATEGORIES, SENTIMENT_LABELS

DATASET_COLUMNS = (
    "review_id", "template_id", "product_category", "review_text",
    "rating", "sentiment", "review_date",
)
MODEL_FEATURES = ("review_text",)
TARGET_COLUMN = "sentiment"
RATINGS_BY_SENTIMENT = {"negative": (1, 2), "neutral": (3,), "positive": (4, 5)}


@dataclass(frozen=True)
class TemplateFamily:
    """All variants and sentiment branches of a family belong to one split."""

    family_id: str
    style: str
    split: str
    design: str


# Stable assignments are versioned, not recomputed from generated rows.
TEMPLATE_FAMILIES = (
    TemplateFamily("mixed_tradeoff", "mixed", "train", "Compare two product aspects; close with an overall verdict."),
    TemplateFamily("mixed_expectation", "mixed", "test", "Contrast a purchase expectation with actual use; state the net outcome."),
    TemplateFamily("negated_quality", "negated", "train", "Negate a quality judgment, with context resolving the final stance."),
    TemplateFamily("negated_repurchase", "negated", "test", "Use negation in a future purchase decision, with a clear reason."),
    TemplateFamily("short_verdict", "short", "train", "One brief direct product verdict."),
    TemplateFamily("short_reaction", "short", "test", "A brief reaction framed as an outcome of use."),
    TemplateFamily("long_usage", "long", "train", "Describe repeated use across multiple aspects, then conclude."),
    TemplateFamily("long_comparison", "long", "test", "Compare needs before purchase with several observations after purchase."),
    TemplateFamily("noisy_typing", "noisy", "train", "Use mild typos or repeated punctuation without changing meaning."),
    TemplateFamily("noisy_shorthand", "noisy", "test", "Use abbreviations or irregular casing without changing meaning."),
)
FAMILY_BY_ID = {family.family_id: family for family in TEMPLATE_FAMILIES}


def _nonempty_string(value: object, column: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{column} must be a nonempty string.")
    return value


def template_family(template_id: str) -> TemplateFamily:
    """Parse family:sentiment:variant; variant is a positive integer ID."""
    value = _nonempty_string(template_id, "template_id")
    parts = value.split(":")
    if (len(parts) != 3 or parts[0] not in FAMILY_BY_ID
            or parts[1] not in SENTIMENT_LABELS
            or re.fullmatch(r"[1-9][0-9]*", parts[2]) is None):
        raise ValueError(f"Invalid template_id: {value!r}")
    return FAMILY_BY_ID[parts[0]]


def validate_record(record: Mapping[str, object]) -> None:
    """Validate a typed record. CSV readers must explicitly parse rating as int.

    Checks structure and label/rating consistency, not the meaning of review text.
    Semantic annotation requires the documented labeling review process.
    """
    if set(record) != set(DATASET_COLUMNS):
        raise ValueError("Record must contain exactly the seven dataset columns.")
    _nonempty_string(record["review_id"], "review_id")
    _nonempty_string(record["review_text"], "review_text")
    category = _nonempty_string(record["product_category"], "product_category")
    if category not in PRODUCT_CATEGORIES:
        raise ValueError("Unknown product_category.")
    sentiment = _nonempty_string(record["sentiment"], "sentiment")
    if sentiment not in SENTIMENT_LABELS:
        raise ValueError("Unknown sentiment.")
    template_id = record["template_id"]
    template_family(template_id)
    if template_id.split(":")[1] != sentiment:
        raise ValueError("Template sentiment branch must match sentiment.")
    rating = record["rating"]
    if type(rating) is not int or rating not in RATINGS_BY_SENTIMENT[sentiment]:
        raise ValueError("rating must be an integer 1–5 consistent with sentiment.")
    review_date = _nonempty_string(record["review_date"], "review_date")
    if re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", review_date) is None:
        raise ValueError("review_date must use YYYY-MM-DD.")
    try:
        date.fromisoformat(review_date)
    except ValueError as exc:
        raise ValueError("review_date must be a valid calendar date.") from exc


def partition_records(
    records: Iterable[Mapping[str, object]],
) -> dict[str, list[dict[str, object]]]:
    """Validate and partition existing records by family, never by individual row.

    Reject duplicate IDs and normalized text shared across train and test.
    Return copies; do not shuffle, write files, or create missing records.
    Empty inputs/splits are permitted during design, not ready for evaluation.
    """
    partitions = {"train": [], "test": []}
    seen_ids = set()
    text_splits = {}
    for record in records:
        validate_record(record)
        review_id = record["review_id"]
        if review_id in seen_ids:
            raise ValueError(f"Duplicate review_id: {review_id!r}")
        seen_ids.add(review_id)
        split = template_family(record["template_id"]).split
        normalized = " ".join(record["review_text"].casefold().split())
        if normalized in text_splits and text_splits[normalized] != split:
            raise ValueError("Duplicate review text crosses train/test boundaries.")
        text_splits[normalized] = split
        partitions[split].append(dict(record))
    return partitions
