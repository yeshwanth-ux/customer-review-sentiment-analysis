"""Test filesystem failures and logging behavior using temporary resources."""

import io
import logging
import re

import pytest

from src import utils


def test_directory_creation_is_recursive_and_idempotent(tmp_path):
    expected = tmp_path / "nested" / "output"
    assert utils.ensure_directory("nested/output", root=tmp_path) == expected
    assert utils.ensure_directory(expected, root=tmp_path) == expected
    assert expected.is_dir()


def test_directory_creation_rejects_existing_file(tmp_path):
    path = tmp_path / "file.txt"
    path.touch()
    with pytest.raises(NotADirectoryError):
        utils.ensure_directory(path, root=tmp_path)


def test_validate_existing_file(tmp_path, monkeypatch):
    path = tmp_path / "input.csv"
    path.touch()
    monkeypatch.chdir(tmp_path.parent)
    assert utils.validate_path("input.csv", root=tmp_path, kind="file") == path


def test_validate_missing_path(tmp_path):
    with pytest.raises(FileNotFoundError):
        utils.validate_path("missing.csv", root=tmp_path)
    assert utils.validate_path("missing.csv", root=tmp_path, must_exist=False) == tmp_path / "missing.csv"
    assert not (tmp_path / "missing.csv").exists()


@pytest.mark.parametrize("path", ["../outside", "nested/../../outside"])
def test_reject_traversal(tmp_path, path):
    with pytest.raises(ValueError, match="outside"):
        utils.ensure_directory(path, root=tmp_path)
    assert not (tmp_path.parent / "outside").exists()


def test_reject_absolute_path_outside_root(tmp_path):
    with pytest.raises(ValueError, match="outside"):
        utils.validate_path(tmp_path.parent, root=tmp_path)


@pytest.mark.parametrize("path", ["", " ", "\t"])
def test_reject_blank_path(tmp_path, path):
    with pytest.raises(ValueError, match="blank"):
        utils.validate_path(path, root=tmp_path)


def test_reject_invalid_kind(tmp_path):
    with pytest.raises(ValueError, match="kind"):
        utils.validate_path(tmp_path, root=tmp_path, kind="invalid")


def test_reject_directory_when_file_required(tmp_path):
    with pytest.raises(IsADirectoryError):
        utils.validate_path(tmp_path, root=tmp_path, kind="file")


def test_create_project_directories_uses_configuration(tmp_path, monkeypatch):
    paths = (tmp_path / "raw", tmp_path / "models")
    ensure_directory = utils.ensure_directory
    monkeypatch.setattr(utils, "PROJECT_DIRECTORIES", paths)
    monkeypatch.setattr(utils, "ensure_directory", lambda p: ensure_directory(p, root=tmp_path))
    assert utils.create_project_directories() == paths
    assert all(path.is_dir() for path in paths)


@pytest.fixture
def isolated_project_logger():
    logger = logging.getLogger(utils.LOGGER_NAME)
    original = (logger.handlers[:], logger.level, logger.propagate)
    logger.handlers = []
    try:
        yield logger
    finally:
        for handler in logger.handlers:
            handler.close()
        logger.handlers, level, logger.propagate = original
        logger.setLevel(level)


def test_repeated_logging_configuration_outputs_once(isolated_project_logger):
    stream = io.StringIO()
    root_handlers = logging.getLogger().handlers[:]
    utils.configure_logging(stream=stream)
    utils.configure_logging(stream=stream)
    utils.get_logger("example_module").warning("hello")
    assert len(isolated_project_logger.handlers) == 1
    assert logging.getLogger().handlers == root_handlers
    assert re.fullmatch(
        r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2} \| WARNING \| "
        r"customer_review_sentiment_analysis.example_module \| hello\n",
        stream.getvalue(),
    )


def test_logging_level_can_be_updated(isolated_project_logger):
    stream = io.StringIO()
    utils.configure_logging("WARNING", stream=stream)
    logger = utils.get_logger("levels")
    logger.info("hidden")
    logger.warning("visible")
    utils.configure_logging("DEBUG")
    logger.debug("debug message")
    assert "hidden" not in stream.getvalue()
    assert "visible" in stream.getvalue()
    assert "debug message" in stream.getvalue()


def test_invalid_logging_level_is_rejected(isolated_project_logger):
    with pytest.raises(ValueError):
        utils.configure_logging("INVALID")
