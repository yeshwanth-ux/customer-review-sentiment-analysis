"""Validate configuration invariants without generating project data."""

import importlib
from pathlib import Path

from src import config


def test_project_root_is_repository_root():
    assert config.PROJECT_ROOT == Path(__file__).resolve().parents[1]


def test_configuration_does_not_depend_on_working_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    importlib.reload(config)
    assert config.RAW_DATASET_PATH == config.PROJECT_ROOT / "data/raw/customer_reviews.csv"
    assert list(tmp_path.iterdir()) == []


def test_all_configured_paths_stay_in_project():
    paths = (*config.PROJECT_DIRECTORIES, config.RAW_DATASET_PATH,
             config.PROCESSED_DATASET_PATH, config.MODEL_PATH, config.REPORT_PATH)
    for path in paths:
        assert path.is_absolute()
        assert path.is_relative_to(config.PROJECT_ROOT)


def test_output_locations_match_directories():
    assert config.PROCESSED_DATASET_PATH.parent == config.PROCESSED_DATA_DIR
    assert config.MODEL_PATH.parent == config.MODELS_DIR
    assert config.REPORT_PATH.parent == config.REPORTS_DIR


def test_dataset_settings():
    assert isinstance(config.RANDOM_SEED, int)
    assert isinstance(config.DATASET_SIZE, int) and config.DATASET_SIZE > 0
    assert config.CATEGORIES == ("negative", "neutral", "positive")
    assert config.CATEGORY_TO_LABEL == {"negative": 0, "neutral": 1, "positive": 2}
