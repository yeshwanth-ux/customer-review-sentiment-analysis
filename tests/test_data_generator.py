"""Generator invariants, reproducibility, capacity failures, and raw CSV writes."""

from collections import Counter
import csv

import pytest

from src import data_generator as generator
from src.config import PRODUCT_CATEGORIES, SENTIMENT_LABELS
from src.schema import DATASET_COLUMNS, RATINGS_BY_SENTIMENT, TEMPLATE_FAMILIES, partition_records, template_family
from src.utils import validate_path


@pytest.fixture(scope="module")
def generated():
    return generator.generate_reviews(3000, seed=42)


def test_size_uniqueness_and_schema(generated):
    assert len(generated) == 3000
    assert len({r["review_id"] for r in generated}) == 3000
    assert len({r["review_text"] for r in generated}) == 3000
    assert len({generator._text_key(r["review_text"]) for r in generated}) == 3000
    assert all(tuple(r) == DATASET_COLUMNS for r in generated)
    partition_records(generated)


def test_balanced_coverage(generated):
    assert Counter(r["sentiment"] for r in generated) == dict.fromkeys(SENTIMENT_LABELS, 1000)
    assert Counter(r["product_category"] for r in generated) == dict.fromkeys(PRODUCT_CATEGORIES, 600)
    styles = Counter(template_family(r["template_id"]).style for r in generated)
    assert styles == dict.fromkeys(("mixed", "negated", "short", "long", "noisy"), 600)
    for r in generated:
        assert r["rating"] in RATINGS_BY_SENTIMENT[r["sentiment"]]
        assert generator.START_DATE.isoformat() <= r["review_date"] <= generator.END_DATE.isoformat()


def test_family_split_has_no_overlap(generated):
    splits = partition_records(generated)
    assert {name: len(rows) for name, rows in splits.items()} == {"train": 2400, "test": 600}
    families = {
        name: {template_family(r["template_id"]).family_id for r in rows}
        for name, rows in splits.items()
    }
    assert families["train"].isdisjoint(families["test"])
    assert families["train"] | families["test"] == {f.family_id for f in TEMPLATE_FAMILIES}
    for rows in splits.values():
        assert {r["sentiment"] for r in rows} == set(SENTIMENT_LABELS)
        assert {r["product_category"] for r in rows} == set(PRODUCT_CATEGORIES)


def test_styles_and_raw_noise_are_preserved(generated):
    for r in generated:
        style = template_family(r["template_id"]).style
        words = len(r["review_text"].split())
        if style == "short":
            assert 1 <= words <= 5
        elif style == "long":
            assert words >= 50
    noisy = [r["review_text"] for r in generated if r["template_id"].startswith("noisy_")]
    assert any("teh " in text for text in noisy)
    assert any("!!!" in text for text in noisy)
    assert any("OVERALL" in text for text in noisy)


def test_seed_reproducibility_and_variation():
    first = generator.generate_reviews(150, seed=7)
    assert first == generator.generate_reviews(150, seed=7)
    assert first != generator.generate_reviews(150, seed=8)


@pytest.mark.parametrize("size", [0, -1, True, 3.5, "3000"])
def test_invalid_sizes(size):
    with pytest.raises(ValueError, match="positive integer"):
        generator.generate_reviews(size)


def test_invalid_seed():
    with pytest.raises(ValueError, match="seed"):
        generator.generate_reviews(10, seed=True)


def test_capacity_failure_is_clear(monkeypatch):
    monkeypatch.setattr(generator, "MODIFIERS", ("new",))
    with pytest.raises(ValueError, match="unique candidates exist"):
        generator.generate_reviews(3000)


def test_capacity_failure_does_not_overwrite_file(tmp_path, monkeypatch, capsys):
    output = tmp_path / "existing.csv"
    output.write_text("keep this file", encoding="utf-8")
    monkeypatch.setattr("sys.argv", ["generator", "--size", "1000000", "--output", str(output)])
    with pytest.raises(SystemExit) as error:
        generator.main()
    assert error.value.code == 1
    assert "Cannot generate" in capsys.readouterr().err
    assert output.read_text(encoding="utf-8") == "keep this file"


def test_csv_round_trip_preserves_raw_text(tmp_path, monkeypatch, generated):
    monkeypatch.setattr(generator, "validate_path", lambda path, **kwargs: validate_path(path, root=tmp_path, **kwargs))
    output = generator.save_reviews(generated, tmp_path / "raw" / "reviews.csv")
    with output.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        assert tuple(reader.fieldnames) == DATASET_COLUMNS
        rows = list(reader)
    for row in rows:
        row["rating"] = int(row["rating"])
    assert rows == generated
    assert list(output.parent.iterdir()) == [output]


def test_save_rejects_duplicates_before_replacing_file(tmp_path, generated):
    output = tmp_path / "reviews.csv"
    output.write_text("original", encoding="utf-8")
    duplicate = {**generated[0], "review_id": "different-id"}
    with pytest.raises(ValueError, match="duplicate review_text"):
        generator.save_reviews([generated[0], duplicate], output)
    assert output.read_text(encoding="utf-8") == "original"


def test_summary_counts(generated):
    summary = generator.summarize(generated)
    assert summary["rows"] == summary["unique_texts"] == summary["unique_normalized_texts"] == 3000
    assert len(summary["templates"]) == 90
    assert sum(summary["templates"].values()) == 3000
