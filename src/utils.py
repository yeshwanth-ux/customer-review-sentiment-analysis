"""Explicit filesystem helpers and reusable project logging configuration."""

import logging
from pathlib import Path
import threading
from typing import Literal, TextIO

from .config import PROJECT_DIRECTORIES, PROJECT_ROOT

LOGGER_NAME = "customer_review_sentiment_analysis"
LOG_FORMAT = "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
_LOG_LOCK = threading.Lock()


def validate_path(
    path: str | Path,
    *,
    root: str | Path = PROJECT_ROOT,
    must_exist: bool = True,
    kind: Literal["file", "directory"] | None = None,
) -> Path:
    """Resolve a path inside root, rejecting traversal and escaping symlinks.

    Relative paths are anchored to root, never to the current working directory.
    Missing paths are allowed only with must_exist=False. Existing paths must
    match kind when supplied. This validation is not a filesystem security sandbox.
    """
    if not str(path).strip():
        raise ValueError("Path must not be blank.")
    if kind not in (None, "file", "directory"):
        raise ValueError("kind must be 'file', 'directory', or None.")
    base = Path(root).expanduser().resolve()
    candidate = Path(path).expanduser()
    resolved = (candidate if candidate.is_absolute() else base / candidate).resolve()
    if not resolved.is_relative_to(base):
        raise ValueError(f"Path is outside the allowed root: {resolved}")
    if not resolved.exists():
        if must_exist:
            raise FileNotFoundError(resolved)
        return resolved
    if kind == "file" and not resolved.is_file():
        raise IsADirectoryError(f"Expected a file: {resolved}")
    if kind == "directory" and not resolved.is_dir():
        raise NotADirectoryError(f"Expected a directory: {resolved}")
    return resolved


def ensure_directory(path: str | Path, *, root: str | Path = PROJECT_ROOT) -> Path:
    """Create a directory and its parents inside root; safe to call repeatedly."""
    directory = validate_path(path, root=root, must_exist=False, kind="directory")
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def create_project_directories() -> tuple[Path, ...]:
    """Create configured project directories on explicit request only."""
    return tuple(ensure_directory(path) for path in PROJECT_DIRECTORIES)


def configure_logging(
    level: int | str = logging.INFO, *, stream: TextIO | None = None
) -> logging.Logger:
    """Configure one project-owned handler without changing the root logger.

    Repeated calls reuse the handler and update its level/format. Child loggers
    share it; propagation stops here to avoid duplicate output from root handlers.
    """
    logger = logging.getLogger(LOGGER_NAME)
    with _LOG_LOCK:
        logger.setLevel(level)
        handler = next(
            (h for h in logger.handlers if getattr(h, "_sentiment_handler", False)),
            None,
        )
        if handler is None:
            handler = logging.StreamHandler(stream)
            handler._sentiment_handler = True
            logger.addHandler(handler)
        elif stream is not None:
            handler.setStream(stream)
        handler.setLevel(level)
        handler.setFormatter(logging.Formatter(LOG_FORMAT, datefmt="%Y-%m-%d %H:%M:%S"))
        logger.propagate = False
    return logger


def get_logger(module_name: str) -> logging.Logger:
    """Return a module logger; call configure_logging once in the entry point."""
    return logging.getLogger(f"{LOGGER_NAME}.{module_name}")
