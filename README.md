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
│   └── .gitkeep
├── src/
│   └── __init__.py
├── models/
│   └── .gitkeep
├── reports/
│   └── .gitkeep
├── tests/
│   └── __init__.py
├── .gitignore
├── requirements.txt
└── README.md
```

## Setup

Create and activate a Python virtual environment in PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## Data

`data/raw/customer_reviews.csv` currently contains only the proposed column header:
`review_id,review_text,sentiment`. Add the actual review dataset before analysis
or training. No sample reviews or sentiment labels have been fabricated.

Store prepared datasets in `data/processed/`, exploratory notebooks in
`notebooks/`, reusable Python code in `src/`, trained models in `models/`, and
analysis outputs in `reports/`. Generated processed data, models, and reports
are ignored by Git; `.gitkeep` files preserve the empty directories.

## Project status

The directory scaffold and dependency list are ready. Data processing, model
training, evaluation, and tests have not yet been implemented.
