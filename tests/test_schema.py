"""In-memory contract fixtures only; no review dataset is generated or saved."""

import pytest

from src import config, schema


@pytest.fixture
def record():
    return dict(zip(schema.DATASET_COLUMNS, (
        "fixture-1", "short_verdict:positive:1", "books", "Very useful.",
        5, "positive", "2026-12-01",
    )))


def test_columns_and_features():
    assert schema.DATASET_COLUMNS == (
        "review_id", "template_id", "product_category", "review_text",
        "rating", "sentiment", "review_date",
    )
    assert schema.MODEL_FEATURES == ("review_text",)
    assert schema.TARGET_COLUMN == "sentiment"
    assert set(schema.RATINGS_BY_SENTIMENT) == set(config.SENTIMENT_LABELS)


@pytest.mark.parametrize("sentiment,rating", [
    ("negative", 1), ("negative", 2), ("neutral", 3), ("positive", 4), ("positive", 5),
])
def test_all_allowed_ratings(record, sentiment, rating):
    record.update(sentiment=sentiment, rating=rating, template_id=f"short_verdict:{sentiment}:1")
    schema.validate_record(record)


@pytest.mark.parametrize("column,value", [
    ("review_id", " "), ("review_text", ""), ("review_text", None),
    ("product_category", "unknown"), ("sentiment", "mixed"),
    ("sentiment", []), ("template_id", "unregistered:positive:1"),
    ("template_id", "short_verdict:negative:1"),
    ("template_id", "short_verdict:positive:0"), ("template_id", None),
    ("rating", 0), ("rating", 6), ("rating", 3), ("rating", 5.0),
    ("rating", "5"), ("rating", True), ("review_date", "2026-02-30"),
    ("review_date", "2026-1-01"), ("review_date", "2026-12-01T00:00:00"),
])
def test_invalid_values_are_rejected(record, column, value):
    record[column] = value
    with pytest.raises(ValueError):
        schema.validate_record(record)


def test_missing_and_extra_columns(record):
    with pytest.raises(ValueError):
        schema.validate_record({**record, "extra": 1})
    record.pop("rating")
    with pytest.raises(ValueError):
        schema.validate_record(record)


def test_families_cover_every_style_in_both_splits():
    families = schema.TEMPLATE_FAMILIES
    assert len({family.family_id for family in families}) == len(families)
    styles = {"mixed", "negated", "short", "long", "noisy"}
    for split in ("train", "test"):
        assert {f.style for f in families if f.split == split} == styles
    for family in families:
        for sentiment in config.SENTIMENT_LABELS:
            assert schema.template_family(f"{family.family_id}:{sentiment}:2") == family


def test_partition_keeps_all_variants_and_labels_of_family_together(record):
    negative = {**record, "review_id": "fixture-2", "sentiment": "negative",
                "rating": 1, "template_id": "short_verdict:negative:2",
                "review_text": "Unusable."}
    held_out = {**record, "review_id": "fixture-3",
                "template_id": "short_reaction:positive:1", "review_text": "It helped."}
    result = schema.partition_records([record, negative, held_out])
    assert result["train"] == [record, negative]
    assert result["test"] == [held_out]
    result["train"][0]["rating"] = 4
    assert record["rating"] == 5


def test_duplicate_ids_rejected(record):
    with pytest.raises(ValueError, match="review_id"):
        schema.partition_records([record, record])


def test_duplicate_text_cannot_cross_splits(record):
    duplicate = {**record, "review_id": "fixture-2",
                 "template_id": "short_reaction:positive:1", "review_text": " VERY   USEFUL. "}
    with pytest.raises(ValueError, match="text crosses"):
        schema.partition_records([record, duplicate])


def test_empty_partition_does_not_generate_records():
    assert schema.partition_records([]) == {"train": [], "test": []}
