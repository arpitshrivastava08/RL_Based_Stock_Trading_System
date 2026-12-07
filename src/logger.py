"""
logger.py — Centralized logging.

Every module calls get_logger(__name__). Output goes to stdout and to a UTF-8
log file under <project root>/logs/, so non-ASCII characters (₹, →) never crash
logging on Windows consoles that use a legacy code page.
"""

import logging
import os
import sys

from config import LOGS_DIR, config

_FORMAT = logging.Formatter(
    fmt="%(asctime)s | %(levelname)-8s | %(name)-25s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)


def _safe_stdout():
    """Make stdout tolerate characters the console code page can't encode."""
    try:
        sys.stdout.reconfigure(errors="replace")
    except (AttributeError, ValueError):  # pragma: no cover - exotic streams
        pass
    return sys.stdout


def get_logger(name: str, log_level: str = None, log_file: str = None) -> logging.Logger:
    """
    Return a logger that writes to both the console and a log file.

    Args:
        name: Logger name (typically __name__ of the calling module)
        log_level: Logging level string (defaults to config.LOG_LEVEL)
        log_file: Log file path; relative names are placed in <root>/logs/
    """
    log_level = log_level or config.LOG_LEVEL
    log_file = log_file or config.LOG_FILE
    if not os.path.isabs(log_file):
        log_file = os.path.join(LOGS_DIR, os.path.basename(log_file))
    os.makedirs(os.path.dirname(log_file), exist_ok=True)

    logger = logging.getLogger(name)
    logger.setLevel(getattr(logging, log_level.upper(), logging.INFO))
    logger.propagate = False

    if not logger.handlers:
        ch = logging.StreamHandler(_safe_stdout())
        ch.setFormatter(_FORMAT)
        logger.addHandler(ch)

        fh = logging.FileHandler(log_file, mode="a", encoding="utf-8")
        fh.setFormatter(_FORMAT)
        logger.addHandler(fh)

    return logger
