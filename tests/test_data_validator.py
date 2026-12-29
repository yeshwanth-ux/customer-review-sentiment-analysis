"""Validation must reject corruption without fixing data or overwriting raw CSV."""

import csv
import io
import json

import pytest

from src import data_validator as validator
from src.data_generator import generate_reviews
from src.schema import DATASET_COLUMNS


def as_csv(rows, header=DATASET_COLUMNS):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=header)
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode("utf-8")


@pytest.fixture(scope="module")
def reviews():
    return generate_reviews(3000)


@pytest.fixture
def row(reviews):
    return dict(reviews[0])


def codes(content):
    return validator.audit_csv(content)[1]["issue_counts"]


def test_full_dataset_passes_and_reports_coverage(reviews):
    parsed, report = validator.audit_csv(as_csv(reviews))
    assert parsed == reviews
    assert report["status"] == "passed"
    assert report["error_count"] == 0
    assert report["mixed_negated_checks_passed"] == {"mixed": 600, "negated": 600}
    assert len(report["mixed_negated_examples"]) == 12
    assert report["distribution"]["splits"] == {"train": 2400, "test": 600}
    assert report["model_features"] == ["review_text"]
    assert report["rating_used_as_feature"] is False


@pytest.mark.parametrize("field", DATASET_COLUMNS)
def test_blank_required_fields_rejected(row, field):
    row[field] = " "
    assert "missing_value" in codes(as_csv([row]))


@pytest.mark.parametrize("value", ["3.0", "True", "NaN", "five"])
def test_rating_type_rejected(row, value):
    row["rating"] = value
    assert "rating_type" in codes(as_csv([row]))


@pytest.mark.parametrize("value", [-1, 0, 6])
def test_rating_out_of_range(row, value):
    row["rating"] = value
    assert "schema_violation" in codes(as_csv([row]))


@pytest.mark.parametrize("field,value", [
    ("sentiment", "mixed"), ("product_category", "food"),
    ("review_date", "2025-02-30"), ("template_id", "missing:neutral:1"),
])
def test_invalid_schema_values(row, field, value):
    row[field] = value
    assert "schema_violation" in codes(as_csv([row]))


def test_rating_sentiment_mismatch(reviews):
    row = dict(next(r for r in reviews if r["sentiment"] == "positive"))
    row["rating"] = 1
    assert "schema_violation" in codes(as_csv([row]))


def test_unknown_variant(row):
    family, label, _ = row["template_id"].split(":")
    row["template_id"] = f"{family}:{label}:999"
    assert "unknown_template_variant" in codes(as_csv([row]))


def test_text_label_mismatch_detected_even_when_rating_and_template_label_agree(reviews):
    row = dict(next(r for r in reviews if r["template_id"].startswith("mixed_tradeoff:positive:")))
    row.update(sentiment="negative", rating=1,
               template_id=row["template_id"].replace(":positive:", ":negative:"))
    result = codes(as_csv([row]))
    assert "text_label_mismatch" in result
    assert "mixed_negated_rule" in result


@pytest.mark.parametrize("family", ["mixed_tradeoff", "mixed_expectation", "negated_quality", "negated_repurchase"])
def test_mixed_and_negated_corruption_rejected(reviews, family):
    row = dict(next(r for r in reviews if r["template_id"].startswith(family + ":")))
    row["review_text"] = "The product exists."
    result = codes(as_csv([row]))
    assert "mixed_negated_rule" in result
    assert "text_template_mismatch" in result


def test_duplicate_ids_and_text_rejected(row):
    duplicate = dict(row)
    result = codes(as_csv([row, duplicate]))
    assert "duplicate_review_id" in result
    assert "duplicate_review_text" in result
    duplicate.update(review_id="unique", review_text="  " + row["review_text"].upper() + " ")
    assert "duplicate_review_text" in codes(as_csv([row, duplicate]))


def test_repeated_template_ids_are_normal(reviews):
    first = reviews[0]
    second = next(r for r in reviews if r["template_id"] == first["template_id"] and r["review_id"] != first["review_id"])
    assert validator.audit_csv(as_csv([first, second]))[1]["status"] == "passed"


@pytest.mark.parametrize("content", [
    b"", b"review_id,rating\n1,5\n", b"\xff\xfe",
    (",".join(DATASET_COLUMNS) + "\n1,2\n").encode(),
    (",".join(DATASET_COLUMNS) + '\n"unterminated').encode(),
])
def test_malformed_inputs_fail(content):
    assert validator.audit_csv(content)[1]["status"] == "failed"


def test_rating_feature_leakage_is_rejected(row, monkeypatch):
    monkeypatch.setattr(validator, "MODEL_FEATURES", ("review_text", "rating"))
    assert "feature_leakage" in codes(as_csv([row]))


@pytest.fixture
def paths(tmp_path, monkeypatch):
    raw, processed, reports = (tmp_path / name for name in ("raw", "processed", "reports"))
    raw.mkdir()
    monkeypatch.setattr(validator, "RAW_DATA_DIR", raw)
    monkeypatch.setattr(validator, "PROCESSED_DATA_DIR", processed)
    monkeypatch.setattr(validator, "REPORTS_DIR", reports)
    return raw / "reviews.csv", processed / "validated.csv", reports / "quality.json"


def test_pipeline_preserves_bytes_and_writes_report(paths, reviews):
    source, output, report_path = paths
    original = as_csv(reviews)
    source.write_bytes(original)
    report = validator.run_validation(source, output, report_path)
    assert report["output_written"] and report["raw_unchanged"]
    assert report["source_sha256_before"] == report["source_sha256_after"] == report["output_sha256"]
    assert source.read_bytes() == output.read_bytes() == original
    assert json.loads(report_path.read_text())["status"] == "passed"


def test_failed_validation_leaves_existing_output_untouched(paths):
    source, output, report_path = paths
    source.write_bytes(b"bad,header\n")
    output.parent.mkdir()
    output.write_text("previous validated data")
    report = validator.run_validation(source, output, report_path)
    assert not report["output_written"]
    assert report["status"] == "failed"
    assert output.read_text() == "previous validated data"
    assert source.read_bytes() == b"bad,header\n"


def test_source_output_alias_and_raw_destinations_rejected(paths, row):
    source, output, report = paths
    source.write_bytes(as_csv([row]))
    with pytest.raises(ValueError, match="different paths"):
        validator.run_validation(source, source, report)
    with pytest.raises(ValueError, match="raw files are read-only"):
        validator.run_validation(source, source.parent / "other.csv", report)
    with pytest.raises(ValueError):
        validator.run_validation(source, output, source.parent / "report.json")


def test_cli_failure_returns_nonzero(paths, monkeypatch):
    source, output, report = paths
    source.write_bytes(b"bad,header\n")
    monkeypatch.setattr("sys.argv", ["validator", "--source", str(source), "--output", str(output), "--report", str(report)])
    with pytest.raises(SystemExit) as exc:
        validator.main()
    assert exc.value.code == 1
    assert not output.exists()
