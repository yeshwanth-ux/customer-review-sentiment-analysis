# Dataset validation and sentiment consistency

Run from the repository root using the project environment:

```powershell
.\.venv\Scripts\python.exe -m src.data_validator
.\.venv\Scripts\python.exe -m pytest -q
```

The validator reads `data/raw/customer_reviews.csv` without modifying it.
Successful validation writes `data/processed/validated_reviews.csv` as an exact
byte copy and writes `reports/dataset_quality_summary.json`. These generated
artifacts are ignored by Git. The source path can be selected with `--source`;
`--output` must remain under `data/processed`, and `--report` under `reports`.
Source/output/report path collisions and destinations in the raw directory are
rejected, including resolved path/symlink escapes from those output directories.

No corrections, label changes, text normalization, deduplication, row removal,
or shuffling are performed. On validation failure, the command exits with code 1,
writes a failed quality report, and leaves any previous validated CSV untouched.
Consult the latest report's `status`, `output_written`, and source hash before
using an existing processed file; an old file may belong to an earlier run.
I/O/path errors also return a nonzero exit code and may prevent report creation.

## Checks

- Exact ordered schema: all seven required columns, no extra/duplicate columns,
  consistent row width, valid UTF-8 and CSV quoting, and a nonempty dataset.
- Every field is nonblank. String fields are retained exactly. CSV rating tokens
  are explicitly parsed as integers; floats, booleans, and nonnumeric tokens fail.
  Product/sentiment categories, real ISO dates, 1–5 rating range, template syntax,
  and rating/label compatibility use the existing schema validator.
- Review IDs must be unique. Text must be unique even after casefolding and
  whitespace collapsing for comparison only. Original text is never changed.
- Template family and variant must exist in the current approved library. Text
  must match that family, variant, and product category. The intended label is
  determined by matching against all approved sentiment branches, then compared
  with the stored label. Rating/label consistency is checked separately, so
  changing the label, template branch, and rating together cannot hide a text
  mismatch.
- Mixed review checks require both the aspect balance and the correct overall
  stance. Negated checks require the entire relevant negation-scope clause, not
  the presence of isolated positive/negative words. Short/long length guidelines
  are also enforced for this generated corpus.
- Fixed family assignments determine training/test membership. The summary
  verifies normalized cross-split text separation and records family/template
  distributions. Repeated template IDs are expected: one template generates
  multiple unique reviews. They are counted, not treated as duplicate reviews.
- The feature allowlist must be exactly `("review_text",)`. Rating is never a
  feature; it remains metadata in the CSV for auditing. Identifiers, category,
  date, template ID, and the target label are also excluded from input features.

`src/data_validator.py` contains the audit and CLI. The quality report includes
row counts, error codes with CSV record positions (header is row 1), sample
mixed/negated checks, distributions, feature settings, and SHA-256 hashes.

## Inspected results

| Check | Result |
| --- | --- |
| Records read / schema-valid records | 3,000 / 3,000 |
| Validation errors | 0 |
| Unique raw / comparison-normalized text | 3,000 / 3,000 |
| Sentiment counts | 1,000 negative; 1,000 neutral; 1,000 positive |
| Train / test rows | 2,400 / 600 |
| Distinct template IDs / repeated uses beyond first use | 90 / 2,910 |
| Family overlap between splits | None |
| Mixed rule checks passed | 600 |
| Negated rule checks passed | 600 |
| Rating used as model feature | No |
| Raw and validated CSV SHA-256 | `0012b2c2d7d911c7a03589165850ef9be94744d237e52754af68957f61d48b8f` |

The raw hash before and after validation is identical, and the validated CSV
has that same hash. The JSON includes one actual example for each of the 12
mixed/negated family/sentiment combinations. Examples inspected include:

| Clause in actual review | Label | Reason |
| --- | --- | --- |
| looks appealing, but using it is frustrating ... dissatisfied overall | negative | Minor appearance benefit does not outweigh dissatisfaction. |
| useful aspects and equally noticeable drawbacks ... neither pleased nor disappointed | neutral | Balanced aspects and an explicit neutral verdict. |
| minor drawback, but using it is a pleasure ... pleased overall | positive | Overall satisfaction outweighs the minor drawback. |
| not satisfying ... disappointed | negative | Negation applies to satisfaction. |
| not exceptional and not disappointing ... simply average | neutral | Neither exceptional nor disappointing indicates an average stance. |
| not disappointing at all ... satisfied | positive | Negated disappointment is resolved by explicit satisfaction. |
| would not choose it again ... falls short of my needs | negative | Rejection of repurchase expresses dissatisfaction. |
| would not favor or avoid it ... merely adequate | neutral | Neither preference nor rejection. |
| would not hesitate to choose it again ... meets my needs very well | positive | Negating hesitation expresses approval, not rejection. |

The full test suite passes with 106 tests. New tests cover missing fields,
invalid categories/types/ranges/dates, unknown variants, duplicates, corrupted
mixed/negated text, deliberate relabeling, feature leakage, failed publication,
and byte-for-byte source/output preservation.

## Interpretation

These checks validate the current synthetic template contract, not unrestricted
natural-language sentiment. The provenance check uses the generation library;
the explicit mixed/negated clause rules provide a separate rule check but are
still template-specific. No independent human annotation audit is claimed.
New legitimate free-form reviews will be flagged until a suitable annotation
process is designed. Shared phrases and near-duplicate paraphrases are not
proof of real-world generalization, even with disjoint full template families.
No model has been trained or evaluated in this step.
