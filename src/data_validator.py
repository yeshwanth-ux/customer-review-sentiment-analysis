"""Audit the synthetic CSV without cleaning it: python -m src.data_validator."""

import argparse
from collections import Counter
import csv
from functools import lru_cache
import hashlib
import io
from itertools import product
import json
import os
from pathlib import Path
import re
import tempfile

from .config import (
    PROCESSED_DATA_DIR, QUALITY_REPORT_PATH, RAW_DATA_DIR, RAW_DATASET_PATH,
    REPORTS_DIR, VALIDATED_DATASET_PATH,
)
from .data_generator import FRAMES, MIXED, MODIFIERS, NEGATED, PRODUCTS, REPURCHASE, STANCES, VERDICTS, summarize
from .schema import DATASET_COLUMNS, MODEL_FEATURES, SENTIMENT_LABELS, template_family, validate_record

# Explicit reviewed clauses: negation scope/overall stance, not keyword voting.
MIXED_RULES = {
    "negative": ("it looks appealing, but using it is frustrating", "I am dissatisfied overall"),
    "neutral": ("useful aspects and equally noticeable drawbacks", "neither pleased nor disappointed overall"),
    "positive": ("minor drawback, but using it is a pleasure", "I am pleased overall"),
}
NEGATED_RULES = {
    "negated_quality": {
        "negative": "not satisfying, and the result leaves me disappointed",
        "neutral": "not exceptional and not disappointing; it is simply average",
        "positive": "not disappointing at all; the result leaves me satisfied",
    },
    "negated_repurchase": {
        "negative": "would not choose it again because it falls short of my needs",
        "neutral": "would not favor or avoid it next time because it is merely adequate",
        "positive": "would not hesitate to choose it again because it meets my needs very well",
    },
}


def _digest(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


@lru_cache(maxsize=450)
def _allowed_texts(family_id: str, variant: int, category: str) -> dict[str, str]:
    """Map exact approved text to its intended label, independently of row label.

    This is a provenance check against the current template library, not a
    general-purpose sentiment classifier. No generated dataset is recreated.
    """
    texts = {}
    frame = FRAMES[family_id][variant - 1]
    for sentiment, item, modifier in product(SENTIMENT_LABELS, PRODUCTS[category], MODIFIERS):
        text = frame.format(
            modifier=modifier, item=item, verdict=VERDICTS[sentiment][variant - 1],
            stance=STANCES[sentiment], mixed=MIXED[sentiment],
            negated=NEGATED[sentiment], repurchase=REPURCHASE[sentiment],
        )
        if text in texts and texts[text] != sentiment:
            raise ValueError("Template library produces text with conflicting labels.")
        texts[text] = sentiment
    return texts


def audit_csv(content: bytes) -> tuple[list[dict], dict]:
    """Return parsed typed records and an error-collecting quality report.

    CSV ratings are explicitly parsed; raw text and every other value are kept
    unchanged. Duplicate template IDs are expected repeated template uses.
    """
    records, issues = [], []
    report = {"status": "failed", "rows_read": 0, "issues": issues,
              "model_features": list(MODEL_FEATURES), "rating_used_as_feature": "rating" in MODEL_FEATURES}

    def issue(row: int, code: str, message: str) -> None:
        issues.append({"row": row, "code": code, "message": message})

    if MODEL_FEATURES != ("review_text",):
        issue(0, "feature_leakage", "Only review_text may be a model feature.")
    seen_ids, seen_texts = {}, {}
    rule_counts, examples = Counter(), {}
    try:
        reader = csv.reader(io.StringIO(content.decode("utf-8"), newline=""), strict=True)
        header = next(reader, None)
        report["columns"] = header
        if header != list(DATASET_COLUMNS):
            issue(1, "invalid_header", "Expected exactly the seven schema columns in their defined order.")
        else:
            for row_number, values in enumerate(reader, 2):
                report["rows_read"] += 1
                if len(values) != len(DATASET_COLUMNS):
                    issue(row_number, "column_count", "Record has missing or extra CSV fields.")
                    continue
                record = dict(zip(DATASET_COLUMNS, values))
                for column in DATASET_COLUMNS:
                    if not record[column].strip():
                        issue(row_number, "missing_value", f"{column} is blank.")
                for column, seen, key in (
                    ("review_id", seen_ids, record["review_id"]),
                    ("review_text", seen_texts, " ".join(record["review_text"].casefold().split())),
                ):
                    if key:
                        if key in seen:
                            issue(row_number, f"duplicate_{column}", f"Duplicates CSV row {seen[key]} (text uses case/whitespace comparison).")
                        else:
                            seen[key] = row_number
                if re.fullmatch(r"-?[0-9]+", record["rating"]) is None:
                    issue(row_number, "rating_type", "rating must be an integer token, not a float, boolean, or blank.")
                    continue
                try:
                    record["rating"] = int(record["rating"])
                    validate_record(record)
                except ValueError as exc:
                    issue(row_number, "schema_violation", str(exc))
                    continue
                records.append(record)
                family = template_family(record["template_id"])
                variant = int(record["template_id"].split(":")[2])
                if variant > len(FRAMES[family.family_id]):
                    issue(row_number, "unknown_template_variant", "Variant is not in the approved template library.")
                    continue
                intended = _allowed_texts(family.family_id, variant, record["product_category"]).get(record["review_text"])
                if intended is None:
                    issue(row_number, "text_template_mismatch", "Text does not match this family, variant, and product category.")
                elif intended != record["sentiment"]:
                    issue(row_number, "text_label_mismatch", f"Approved text expresses {intended}, not its stored label.")
                if family.style in ("mixed", "negated"):
                    clauses = (MIXED_RULES[record["sentiment"]] if family.style == "mixed"
                               else (NEGATED_RULES[family.family_id][record["sentiment"]],))
                    if not all(clause in record["review_text"] for clause in clauses):
                        issue(row_number, "mixed_negated_rule", "Text fails the explicit overall-stance/negation-scope rule.")
                    else:
                        rule_counts[family.style] += 1
                        examples.setdefault(f"{family.family_id}:{record['sentiment']}", {
                            "review_id": record["review_id"], "template_id": record["template_id"],
                            "review_text": record["review_text"], "sentiment": record["sentiment"],
                            "rating": record["rating"], "rule": list(clauses),
                        })
                word_count = len(record["review_text"].split())
                if (family.style == "short" and not 1 <= word_count <= 5
                        or family.style == "long" and word_count < 50):
                    issue(row_number, "style_length", "Review violates its short/long length rule.")
    except (UnicodeDecodeError, csv.Error) as exc:
        issue(0, "invalid_csv", str(exc))
    if report["rows_read"] == 0:
        issue(0, "empty_dataset", "Dataset must contain at least one review.")
    report["schema_valid_rows"] = len(records)
    report["mixed_negated_checks_passed"] = dict(rule_counts)
    report["mixed_negated_examples"] = examples
    if not issues:
        # Also audits family separation and any normalized cross-split duplicates.
        try:
            report["distribution"] = summarize(records)
            report["template_id_audit"] = {
                "distinct_template_ids": len(report["distribution"]["templates"]),
                "repeated_template_uses": len(records) - len(report["distribution"]["templates"]),
                "note": "Repeated template IDs are expected; review IDs and review text must be unique.",
                "family_overlap_between_splits": [],
            }
        except ValueError as exc:
            issue(0, "split_violation", str(exc))
    report["issue_counts"] = dict(Counter(item["code"] for item in issues))
    report["error_count"] = len(issues)
    report["status"] = "passed" if not issues else "failed"
    report["limitations"] = (
        "Exact template provenance and explicit mixed/negated rule checks for this synthetic corpus; "
        "not independent human annotation or general semantic validation. Shared sentiment phrases "
        "may occur across distinct template families. Raw text is never cleaned."
    )
    return records, report


def _atomic_write(path: Path, content: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
            temporary = Path(handle.name)
            handle.write(content)
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def run_validation(
    source: str | Path = RAW_DATASET_PATH,
    output: str | Path = VALIDATED_DATASET_PATH,
    quality_report: str | Path = QUALITY_REPORT_PATH,
) -> dict:
    """Audit source, report failures, and publish only a fully validated snapshot.

    Output is an exact byte copy: no correction, row removal, shuffling, or text
    normalization. On failed validation an existing validated file is left alone;
    the new failed report explicitly states that no output was written.
    """
    source, output, quality_report = (Path(p).resolve() for p in (source, output, quality_report))
    if len({source, output, quality_report}) != 3:
        raise ValueError("Source, validated dataset, and report must be different paths.")
    if (not output.is_relative_to(PROCESSED_DATA_DIR.resolve())
            or not quality_report.is_relative_to(REPORTS_DIR.resolve())
            or output.is_relative_to(RAW_DATA_DIR.resolve())
            or quality_report.is_relative_to(RAW_DATA_DIR.resolve())):
        raise ValueError("Output must be under data/processed and report under reports; raw files are read-only.")
    content = source.read_bytes()
    _, report = audit_csv(content)
    report.update(source=str(source), output=str(output), source_sha256_before=_digest(content), output_written=False)
    current_hash = _digest(source.read_bytes())
    report["source_sha256_after"] = current_hash
    report["raw_unchanged"] = current_hash == report["source_sha256_before"]
    if not report["raw_unchanged"]:
        raise RuntimeError("Source changed during validation; no output published.")
    if report["status"] == "passed":
        _atomic_write(output, content)
        report["output_written"] = True
        report["output_sha256"] = _digest(output.read_bytes())
    _atomic_write(quality_report, (json.dumps(report, indent=2) + "\n").encode("utf-8"))
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=RAW_DATASET_PATH)
    parser.add_argument("--output", type=Path, default=VALIDATED_DATASET_PATH)
    parser.add_argument("--report", type=Path, default=QUALITY_REPORT_PATH)
    args = parser.parse_args()
    try:
        report = run_validation(args.source, args.output, args.report)
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"Validation failed: {exc}\n")
    print(json.dumps({key: report[key] for key in (
        "status", "rows_read", "error_count", "issue_counts", "output_written",
        "raw_unchanged", "model_features", "rating_used_as_feature",
    )}, indent=2))
    print(f"Quality summary: {args.report}")
    if report["status"] != "passed":
        parser.exit(1, "Dataset failed validation; validated CSV was not replaced. See quality summary.\n")


if __name__ == "__main__":
    main()
