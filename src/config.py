"""Shared project paths and planning defaults; importing creates no files."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"

RAW_DATASET_PATH = RAW_DATA_DIR / "customer_reviews.csv"
PROCESSED_DATASET_PATH = PROCESSED_DATA_DIR / "customer_reviews_processed.csv"
VALIDATED_DATASET_PATH = PROCESSED_DATA_DIR / "validated_reviews.csv"
QUALITY_REPORT_PATH = REPORTS_DIR / "dataset_quality_summary.json"
MODEL_PATH = MODELS_DIR / "sentiment_model.joblib"
REPORT_PATH = REPORTS_DIR / "evaluation_report.json"

RANDOM_SEED = 42
# Default synthetic generation size; actual CSV size is checked separately.
DATASET_SIZE = 3_000
CATEGORIES = ("negative", "neutral", "positive")
SENTIMENT_LABELS = CATEGORIES
PRODUCT_CATEGORIES = ("electronics", "clothing", "home", "books", "beauty")
CATEGORY_TO_LABEL = {category: label for label, category in enumerate(CATEGORIES)}

PROJECT_DIRECTORIES = (
    RAW_DATA_DIR,
    PROCESSED_DATA_DIR,
    NOTEBOOKS_DIR,
    MODELS_DIR,
    REPORTS_DIR,
)
