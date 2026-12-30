# Customer Review Sentiment Analysis

Project scaffold for preparing customer reviews, exploring text data, and training
sentiment classification models.

## Repository structure

```text
customer-review-sentiment-analysis/
├── data/
│   ├── raw/
│   │   └── customer_reviews.csv
│   └── processed/
│       └── .gitkeep
├── notebooks/
│   ├── .gitkeep
│   └── 01_data_exploration.ipynb
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── data_generator.py
│   ├── data_validator.py
│   ├── schema.py
│   └── utils.py
├── models/
│   └── .gitkeep
├── reports/
│   └── .gitkeep
├── tests/
│   ├── __init__.py
│   ├── test_config.py
│   ├── test_data_generator.py
│   ├── test_data_validator.py
│   ├── test_schema.py
│   └── test_utils.py
├── docs/
│   ├── dataset_design.md
│   ├── dataset_generation.md
│   └── dataset_validation.md
├── scripts/
│   └── verify_environment.py
├── .gitignore
├── requirements.txt
├── requirements-lock.txt
└── README.md
```

## Setup

Use Python 3.12 (verified with 3.12.14). Create and activate a Python virtual
environment in PowerShell from the repository root:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-lock.txt
python -m ipykernel install --sys-prefix --name customer-review-sentiment-analysis --display-name "Python (Customer Review Sentiment Analysis)"
python -m pip check
python scripts/verify_environment.py
```

`requirements.txt` pins the direct project dependencies, including `ipykernel`.
`requirements-lock.txt` records the complete installed dependency set for
Python 3.12 on Windows. Use the lock file to reproduce this environment.

If `python` is not on PATH, replace the first command with the full path to a
Python 3.12 executable. This machine's environment was created using:

```powershell
& "$env:USERPROFILE\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe" -m venv .venv
```

Activation applies to the current terminal session. You can also run commands
directly with `.\.venv\Scripts\python.exe` without activation. If PowerShell
blocks activation, use that executable directly; no execution policy change is
required.

On Windows machines without long-path support, JupyterLab installation can hit
the path-length limit. From the repository root, use an extended path for the
installation command:

```powershell
$projectPython = '\\?\' + (Join-Path (Get-Location).Path '.venv\Scripts\python.exe')
& $projectPython -m pip install -r requirements-lock.txt
```

## Jupyter Notebook

After activation, launch Notebook from the project environment:

```powershell
python -m notebook
```

Select **Python (Customer Review Sentiment Analysis)** in the notebook's kernel
menu. The kernel is installed inside `.venv`, so launch Jupyter from this
environment. Re-register it after recreating or moving the environment.
To confirm a notebook uses the project interpreter, run:

```python
import sys
print(sys.executable)
```

The path should end in `.venv\Scripts\python.exe`. The verification script
checks imports, direct dependency versions, kernel configuration, and execution
in a real kernel. Use `python -m pip freeze` to view all installed versions.
NLTK corpora are not downloaded during environment setup.

### Verified dependency versions

| Package | Version |
| --- | --- |
| Pandas | 3.1.2 |
| NumPy | 2.5.5 |
| Scikit-learn | 1.7.2 |
| NLTK | 3.10.4 |
| Matplotlib | 3.11.2 |
| Seaborn | 0.13.2 |
| Jupyter | 1.1.1 |
| WordCloud | 1.9.6 |
| Joblib | 1.6.0 |
| pytest | 9.2.0 |
| ipykernel | 7.4.0 |

Verified with Python 3.12.14 on Windows: all listed packages import, `pip check`
reports no broken requirements, and the project kernel executes using `.venv`.
Scikit-learn 1.7.2 is pinned because Windows Application Control blocked a
compiled module in 1.10.0 on this machine.

## Data

`data/raw/customer_reviews.csv` contains 3,000 synthetic reviews with this header:
`review_id,template_id,product_category,review_text,rating,sentiment,review_date`.
These are generated examples, not real customer feedback.

Store prepared datasets in `data/processed/`, exploratory notebooks in
`notebooks/`, reusable Python code in `src/`, trained models in `models/`, and
analysis outputs in `reports/`. Generated processed data, models, and reports
are ignored by Git; `.gitkeep` files preserve the empty directories.

See [Dataset design](docs/dataset_design.md) for the seven-column schema,
sentiment rules, rating constraints, template-family registry, separation policy,
and mixed, negated, short, long, and noisy annotation examples. `src/schema.py`
validates typed records and partitions existing records by fixed family
assignments. Only `review_text` is a model feature; rating is audit metadata.
The hand-authored documentation examples remain separate from dataset rows.

Regenerate the raw dataset from the repository root (replaces the raw CSV only
after successful generation and validation):

```powershell
.\.venv\Scripts\python.exe -m src.data_generator --size 3000 --seed 42
```

The command prints counts by sentiment, rating, category, style, split, family,
and full template ID. See [Generation results](docs/dataset_generation.md) for
the inspected distribution, finite capacity policy, and reproducibility details.
Raw typos, punctuation, casing, and shorthand are deliberately preserved.

Validate the raw CSV without regenerating or cleaning it:

```powershell
.\.venv\Scripts\python.exe -m src.data_validator
```

On success this writes `data/processed/validated_reviews.csv` and
`reports/dataset_quality_summary.json`. Validation checks schema, duplicates,
template provenance, text/label/rating agreement, and explicit mixed/negated
rules. Failed validation returns a nonzero exit code and does not replace the
validated CSV. The raw source is never written. See
[Validation results](docs/dataset_validation.md) for details and limitations.
Both generated outputs remain ignored by Git under the existing artifact policy.

## Exploratory data analysis

Open `notebooks/01_data_exploration.ipynb` with the project kernel and run all
cells. Launch Jupyter from the repository root or the `notebooks` directory.
The notebook loads the validated CSV, inspects schema/dtypes and samples, checks
uniqueness and missing values, and analyzes sentiments, ratings, categories,
template counts, styles, text lengths, and family-based splits. It displays raw
mixed, negated, and noisy examples, summary tables, and charts.

Tables, four chart images, and `eda_summary.json` are saved under `reports/eda/`
(ignored generated artifacts). The notebook retains executed cell outputs.
Input file hashes are checked before and after EDA; neither dataset is changed.
Ratings and all derived metadata remain excluded from model features. Designed
class balance and shared synthetic phrasing limit conclusions about real reviews.

## Configuration, utilities, and tests

`src/config.py` defines absolute paths anchored to the repository location,
including raw/processed datasets, the saved model, and the evaluation report.
The random seed defaults to `42`, the generation size to `3,000`, and the
sentiment categories to `negative`, `neutral`, and `positive` (labels 0, 1, 2).
These are generation defaults; validate the actual CSV independently.
Configuration imports do not create directories or generate data.

Filesystem helpers in `src/utils.py` resolve relative paths against the project
root, validate existence and file/directory types, and reject paths or resolved
symlinks outside the allowed root. Pass `root=` to work within another directory.
`ensure_directory` creates parents and is safe to call repeatedly;
`create_project_directories` explicitly creates the configured folders.

```python
from src.config import RAW_DATASET_PATH
from src.utils import configure_logging, get_logger, validate_path

configure_logging("INFO")
logger = get_logger(__name__)
dataset = validate_path(RAW_DATASET_PATH, kind="file")
logger.info("Dataset location: %s", dataset)
```

Logging includes timestamps, severity levels, and module names. Repeated setup
reuses the project handler. Project logs do not propagate to root handlers, so
they are not printed twice; the root logger configuration is left intact.

Run the initial tests from the repository root:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

The suite checks configuration, working-directory independence, directory
creation, invalid paths, logging output/handler reuse, schema rules, and seeded
generation with uniqueness and split invariants, and validation of corrupted
inputs with source preservation. Filesystem tests use
temporary directories and do not change review datasets or produce models.

## Project status

The project environment, pinned dependencies, and Jupyter kernel are configured.
Configuration, filesystem/logging utilities, and their initial tests are ready.
The dataset schema, labeling policy, family split design, and validation tests
are also ready. The raw CSV now contains 3,000 unique synthetic reviews.
All 3,000 passed dataset validation, and a validated copy and quality summary
have been saved locally. Rating remains excluded from model features.
An executed exploratory notebook and initial statistics/visualizations are ready.
Data cleaning, model training, and evaluation have not yet been implemented.
